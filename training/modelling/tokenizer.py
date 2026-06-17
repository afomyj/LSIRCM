# Modified from:
#   MAETok: https://github.com/Hhhhhhao/continuous_tokenizer
#   taming-transformers: https://github.com/CompVis/taming-transformers
#   maskgit: https://github.com/google-research/maskgit
from dataclasses import dataclass, field
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
import dataclasses
import math
from .modules import Encoder, Decoder, TimmViTEncoder, TimmViTDecoder,  SRTimmViTEncoder
from .quantizers.vq import VectorQuantizer
from .quantizers.kl import DiagonalGaussianDistribution
from .quantizers.softvq import SoftVectorQuantizer

from timm import create_model


def mean_flat(x):
    """
    Take the mean over all non-batch dimensions.
    """
    return torch.mean(x, dim=list(range(1, len(x.size()))))


def build_mlp(hidden_size, projector_dim, z_dim):
    return nn.Sequential(
                nn.Linear(hidden_size, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, z_dim),
            )

@dataclass
class ModelArgs:
    enc_type: str = 'vit'
    dec_type: str = 'vit'
    sr_enc_type: str = 'vit'
    
    encoder_model: str = 'vit_base_patch14_dinov2.lvd142m'
    decoder_model: str = 'vit_base_patch14_dinov2.lvd142m'
    sr_encoder_model: str = 'vit_base_patch14_dinov2.lvd142m' 

    in_channels: int=4
    cnn_head_channels: int=64
    num_res_blocks: int=16
    up_scale_factor: int=8

    codebook_embed_dim: int = 32

    num_latent_tokens: int = 1024
    
    enc_patch_size: int = 16
    dec_patch_size: int = 16

    enc_token_drop: float = 0.4
    enc_token_drop_max: float = 0.6

    aux_dec_model: str = 'vit_tiny_patch16_224'
    aux_loss_mask: bool = False
    aux_dec_cls_token: bool = True
    aux_hog_dec: bool = True
    aux_dino_dec: bool = False
    aux_supcls_dec: bool = False
    aux_clip_dec: bool = False
    
    repa: bool = False
    repa_patch_size: int = 16
    repa_model: str = 'vit_base_patch14_dinov2'
    repa_proj_dim: int = 2048
    repa_loss_weight: float = 0.1
    repa_align: str = 'global'
    
    encoder_ch_mult: List[int] = field(default_factory=lambda: [1, 1, 2, 2, 4])
    decoder_ch_mult: List[int] = field(default_factory=lambda: [1, 1, 2, 2, 4])
    z_channels: int = 256

    codebook_size: int = 16384
    codebook_l2_norm: bool = True
    codebook_show_usage: bool = True
    commit_loss_beta: float = 0.25
    entropy_loss_ratio: float = 0.0
    vq_loss_ratio: float = 1.0
    kl_loss_weight: float = 0.000001
    tau: float = 0.1
    num_codebooks: int = 1

    image_size: int = 256
    base_image_size: int = 256
    dropout_p: float = 0.0
    enc_drop_path_rate: float = 0.0
    dec_drop_path_rate: float = 0.0
    
    dec_cls_token: bool = True
    use_ape: bool = True 
    use_rope: bool = False
    rope_mixed: bool = False
    rope_theta: float = 10.0
    
    to_pixel: str = 'linear'
    
    enc_tuning_method: str = 'full'
    sr_enc_tuning_method: str = 'full'
    dec_tuning_method: str = 'full'
    enc_pretrained: bool = True 
    dec_pretrained: bool = False 
    
    vq_mean: float = 0.0
    vq_std: float = 1.0
    


class VQModel(nn.Module, PyTorchModelHubMixin):
    def __init__(self, config: ModelArgs, 
                tags=["arxiv:2412.10958", "image-generation", "32 tokens", "SoftVQ-VAE"], 
                repo_url="https://github.com/Hhhhhhao/continuous_tokenizer", 
                license="apache-2.0"):
        super().__init__()
        self.config = config
        self.vq_mean = config.vq_mean
        self.vq_std = config.vq_std
        self.num_latent_tokens = config.num_latent_tokens
        self.codebook_embed_dim = config.codebook_embed_dim
        
        self.repa = config.repa
        self.repa_loss_weight = config.repa_loss_weight
        self.repa_align = config.repa_align
        if config.repa and config.enc_type == 'vit':
            self.repa_model = create_model(config.repa_model, pretrained=True, img_size=config.image_size, patch_size=config.repa_patch_size)
            for param in self.repa_model.parameters():
                param.requires_grad = False
            self.repa_model.eval()
            repa_z_dim = self.repa_model.embed_dim
            self.repa_z_dim = repa_z_dim
            self.projection = build_mlp(config.codebook_embed_dim, config.repa_proj_dim, repa_z_dim)
            from .lpips.lpips_timm import Normalize, Denormalize
            self.de_scale = Denormalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            self.scale = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        else:
            repa_z_dim = None
        
        
        if config.enc_type == 'cnn':
            if config.encoder_model == 'llamagen_encoder':
                self.encoder = Encoder(ch_mult=config.encoder_ch_mult, z_channels=config.z_channels, dropout=config.dropout_p)
            else:
                raise NotImplementedError
            self.quant_conv = nn.Conv2d(config.z_channels, config.codebook_embed_dim, 1)
        elif config.enc_type == 'vit':
            self.encoder = TimmViTEncoder(
                in_channels=4, num_latent_tokens=config.num_latent_tokens,
                model_name=config.encoder_model,  # 'vit_small_patch14_dinov2.lvd142m', #'vit_base_patch14_dinov2.lvd142m',  #
                model_kwargs={'img_size': config.image_size, 'patch_size': config.enc_patch_size, 'drop_path_rate': config.enc_drop_path_rate},
                pretrained=config.enc_pretrained,
                tuning_method=config.enc_tuning_method,
                tuning_kwargs={'r': 8},
                use_ape=config.use_ape, use_rope=config.use_rope, rope_mixed=config.rope_mixed, rope_theta=config.rope_theta,
                token_drop=config.enc_token_drop,
                token_drop_max=config.enc_token_drop_max,
                base_img_size=config.base_image_size
            )
            self.quant_conv = nn.Linear(self.encoder.embed_dim, config.codebook_embed_dim)
            
        
        if config.dec_type == 'cnn':
            if config.decoder_model == 'llamagen_decoder':
                self.decoder = Decoder(ch_mult=config.decoder_ch_mult, z_channels=config.z_channels, dropout=config.dropout_p)
            else:
                raise NotImplementedError
            self.post_quant_conv = nn.Conv2d(config.codebook_embed_dim, config.z_channels, 1)
        elif config.dec_type == 'vit':
            self.decoder = TimmViTDecoder(
                in_channels=4, num_latent_tokens=config.num_latent_tokens,
                model_name=config.decoder_model,  # 'vit_small_patch14_dinov2.lvd142m', #'vit_base_patch14_dinov2.lvd142m',  #
                model_kwargs={'img_size': config.image_size, 'patch_size': config.dec_patch_size, 'drop_path_rate': config.dec_drop_path_rate, 'latent_dim': config.codebook_embed_dim},
                pretrained=config.dec_pretrained,
                tuning_method=config.dec_tuning_method,
                tuning_kwargs={'r': 8},
                use_ape=config.use_ape, use_rope=config.use_rope, rope_mixed=config.rope_mixed, rope_theta=config.rope_theta,
                cls_token=config.dec_cls_token,
                codebook_embed_dim=config.codebook_embed_dim,
                to_pixel=config.to_pixel,
                base_img_size=config.base_image_size
            )
            self.post_quant_conv = nn.Linear(config.codebook_embed_dim, self.decoder.embed_dim)
        # check movq
        if 'movq' in config.decoder_model:
            self.use_movq = True 
        else:
            self.use_movq = False
        
        
        self.quantize = VectorQuantizer(config.codebook_size, config.codebook_embed_dim, 
                                        config.commit_loss_beta, config.entropy_loss_ratio,
                                        config.codebook_l2_norm, config.codebook_show_usage)

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        quant, emb_loss, info = self.quantize(h)
        
        if self.repa and self.training:
            # get z from repa_encoder
            rescale_x = self.scale(self.de_scale(x))
            z = self.repa_model.forward_features(rescale_x)[:, self.repa_model.num_prefix_tokens:]

            # taking average over spatial dimension
            if self.repa_align == 'global':
                z = z.mean(dim=1)
                z_hat = quant.mean(dim=1)
                # calculate repa loss
                z_hat = self.projection(z_hat)
            elif self.repa_align == 'avg_1d':
                z = F.adaptive_avg_pool1d(z.permute(0, 2, 1), quant.shape[1]).permute(0, 2, 1)
                z_hat = quant
                z_hat = self.projection(z_hat)
            elif self.repa_align == 'avg_1d_shuffle':
                # shuffle the length dimension of z and avg
                indices = torch.randperm(z.shape[1])
                z = F.adaptive_avg_pool1d(z[:, indices, :].permute(0, 2, 1) , quant.shape[1]).permute(0, 2, 1)
                z_hat = quant
                z_hat = self.projection(z_hat)
            elif self.repa_align == 'repeat':
                z_hat = self.projection(quant)
                b, l, d = z_hat.shape
                z_hat = z_hat.unsqueeze(2).expand(-1, -1, z.size(1) // l, -1).reshape(b, -1, d)
            

            z = F.normalize(z, dim=-1)
            z_hat = F.normalize(z_hat, dim=-1)
            proj_loss = mean_flat(-(z * z_hat).sum(dim=-1))
            proj_loss = proj_loss.mean()
            proj_loss *= self.repa_loss_weight
            
            emb_loss += (proj_loss,)
        
        return quant, emb_loss, info

    def decode(self, quant, x=None, h=None, w=None):
        tmp_quant = quant 
        quant = self.post_quant_conv(quant)
        if self.use_movq:
            dec = self.decoder(quant, tmp_quant, h, w)
        else:
            dec = self.decoder(quant, None, h, w)
        return dec

    def decode_code(self, code_b, shape=None, channel_first=True):
        quant_b = self.quantize.get_codebook_entry(code_b, shape, channel_first)
        dec = self.decode(quant_b)
        return dec

    def forward(self, input):
        b, _, h, w = input.size()
        quant, diff, info = self.encode(input)
        self.quant = quant
        dec = self.decode(quant, x=input, h=h, w=w)
        return dec, diff, info


class SoftVQModel(VQModel, PyTorchModelHubMixin):
    def __init__(self, config: ModelArgs, 
                tags=["arxiv:2412.10958", "image-generation", "32 tokens", "SoftVQ-VAE"], 
                repo_url="https://github.com/Hhhhhhao/continuous_tokenizer", 
                license="apache-2.0"):
        super().__init__(config)
        self.quantize = SoftVectorQuantizer(config.codebook_size, config.codebook_embed_dim, 
                                            config.entropy_loss_ratio, 
                                            config.tau,                                   
                                            config.num_codebooks,
                                            config.codebook_l2_norm, config.codebook_show_usage)


class KLModel(VQModel):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.kl_loss_weight = config.kl_loss_weight
        self.quantize = None
        
        if config.enc_type == 'cnn':
            self.quant_conv = nn.Conv2d(config.z_channels, config.codebook_embed_dim * 2, 1)
        elif config.enc_type == 'vit':
            self.quant_conv = nn.Linear(self.encoder.embed_dim, config.codebook_embed_dim * 2)
        

    def encode(self, x):
        h = self.encoder(x)
        if isinstance(h, tuple):
            h = h[0] 
        h = self.quant_conv(h)
        h_posterior = DiagonalGaussianDistribution(h)
        return h_posterior

    def decode(self, z):
        z = self.post_quant_conv(z)
        dec = self.decoder(z)
        return dec

    def decode_code(self, posterior, shape=None):
        z = posterior.sample()
        dec = self.decode(z)
        return dec

    def forward(self, input, sample_posterior=True):
        posterior = self.encode(input)
        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()
        dec = self.decode(z)
        kl_loss = posterior.kl()
        kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]
        diff = (kl_loss * self.kl_loss_weight, torch.tensor(0.), torch.tensor(0.), torch.tensor(0.))
        return dec, diff, None


class AEModel(VQModel):
    def __init__(self, config: ModelArgs,
                tags=["arxiv:2502.03444", "image-generation", "1d-tokenizer", "128 tokens", "MAETok"], 
                repo_url="https://github.com/Hhhhhhao/continuous_tokenizer", 
                license="apache-2.0"):
        super().__init__(config)
        self.quantize = None 



    def encode(self, x):
        
        h = self.encoder(x)
        quant = self.quant_conv(h)
        emb_loss = (torch.tensor(0.), torch.tensor(0.), torch.tensor(0.), torch.tensor(0.))
        info = None
        return quant, emb_loss, info

    def decode(self, quant, x=None, h=None, w=None):
        tmp_quant = quant 
        quant = self.post_quant_conv(quant)
        if self.use_movq:
            dec = self.decoder(quant, tmp_quant, h, w)
        else:
            dec = self.decoder(quant, None, h, w)
        return dec


class MaskAEModel(AEModel):
    def __init__(self, config: ModelArgs,
                tags=["arxiv:2502.03444", "image-generation", "1d-tokenizer", "128 tokens", "MAETok"], 
                repo_url="https://github.com/Hhhhhhao/continuous_tokenizer", 
                license="apache-2.0"):
        config.repa = True # for dinov2 decoder
        super().__init__(config)

        self.aux_loss_mask = config.aux_loss_mask
        
        self.aux_hog_decoder = config.aux_hog_dec
        if self.aux_hog_decoder:
            from .hog import HOGGenerator
            print('Using HOG decoder: ', config.aux_dec_model)
            self.decoder_hog = TimmViTDecoder(
                in_channels=4, 
                num_latent_tokens=config.num_latent_tokens,
                model_name=config.aux_dec_model,
                model_kwargs={'img_size': config.image_size, 'patch_size': config.dec_patch_size, 'drop_path_rate': 0.0, 'latent_dim': config.codebook_embed_dim},
                pretrained=False,
                tuning_method='full',
                tuning_kwargs={'r': 8},
                use_ape=config.use_ape, use_rope=config.use_rope, rope_mixed=config.rope_mixed, rope_theta=config.rope_theta,
                cls_token=config.aux_dec_cls_token,
                codebook_embed_dim=config.codebook_embed_dim,
                to_pixel='identity',
                base_img_size=config.base_image_size
            )
            self.post_quant_conv_hog = nn.Linear(config.codebook_embed_dim, self.decoder_hog.embed_dim)
            self.to_pixel_hog = nn.Linear(self.decoder_hog.embed_dim, 144)
            self.hog_generator = HOGGenerator()
            if 'movq' in config.aux_dec_model:
                self.hog_use_movq = True 
            else:
                self.hog_use_movq = False
        
        self.aux_dino_decoder = config.aux_dino_dec
        if self.aux_dino_decoder:
            print('Using DINO decoder: ', config.aux_dec_model)
            self.decoder_dino = TimmViTDecoder(
                in_channels=4, 
                num_latent_tokens=config.num_latent_tokens,
                model_name=config.aux_dec_model,
                model_kwargs={'img_size': self.repa_model.img_size, 'patch_size': self.repa_model.patch_size, 'drop_path_rate': 0.0, 'latent_dim': config.codebook_embed_dim},
                pretrained=False,
                tuning_method='full',
                tuning_kwargs={'r': 8},
                use_ape=config.use_ape, use_rope=config.use_rope, rope_mixed=config.rope_mixed, rope_theta=config.rope_theta,
                cls_token=config.aux_dec_cls_token,
                codebook_embed_dim=config.codebook_embed_dim,
                to_pixel='identity',
                base_img_size=config.base_image_size
            )
            self.post_quant_conv_dino = nn.Linear(config.codebook_embed_dim, self.decoder_dino.embed_dim)
            self.to_pixel_dino = nn.Linear(self.decoder_dino.embed_dim, self.repa_model.embed_dim)
            if 'movq' in config.aux_dec_model:
                self.dino_use_movq = True 
            else:
                self.dino_use_movq = False
        
        self.aux_clip_decoder = config.aux_clip_dec
        if self.aux_clip_decoder:
            self.clip_model = create_model('vit_so400m_patch14_siglip_gap_224', pretrained=True, img_size=config.image_size, patch_size=config.repa_patch_size)
            for param in self.clip_model.parameters():
                param.requires_grad = False
            self.clip_model.dynamic_img_size = True
            self.clip_model.eval()
            from .lpips.lpips_timm import Normalize, Denormalize
            self.clip_de_scale = Denormalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            self.clip_scale = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            
            print('Using CLIP decoder: ', config.aux_dec_model)
            self.decoder_clip = TimmViTDecoder(
                in_channels=4, 
                num_latent_tokens=config.num_latent_tokens,
                model_name=config.aux_dec_model,
                model_kwargs={'img_size': self.clip_model.img_size, 'patch_size': self.clip_model.patch_size, 'drop_path_rate': 0.0, 'latent_dim': config.codebook_embed_dim},
                pretrained=False,
                tuning_method='full',
                tuning_kwargs={'r': 8},
                use_ape=config.use_ape, use_rope=config.use_rope, rope_mixed=config.rope_mixed, rope_theta=config.rope_theta,
                cls_token=config.aux_dec_cls_token,
                codebook_embed_dim=config.codebook_embed_dim,
                to_pixel='identity',
                base_img_size=config.base_image_size
            )
            self.post_quant_conv_clip = nn.Linear(config.codebook_embed_dim, self.decoder_clip.embed_dim)
            self.to_pixel_clip = nn.Linear(self.decoder_clip.embed_dim, self.clip_model.embed_dim)
            if 'movq' in config.aux_dec_model:
                self.clip_use_movq = True 
            else:
                self.clip_use_movq = False

        def disable_inplace_recursively(module: nn.Module):
            if hasattr(module, 'inplace'):
                module.inplace = False
            
            for child in module.children():
                disable_inplace_recursively(child)
        
        disable_inplace_recursively(self)
        print("All in-place activations have been disabled.")


    def encode(self, x, use_masking=True, mask_ratio_override=None):
        
        h = self.encoder(x)
        if self.training and use_masking:
            h, mask,_ = self.encoder(x, return_mask=True)
        else:
            h,_ = self.encoder(x)
            mask = None
        quant = self.quant_conv(h)
        emb_loss = (torch.tensor(0.), torch.tensor(0.), torch.tensor(0.), torch.tensor(0.))
        info = None
        if self.training:
            return quant, emb_loss, info, mask
        else:
            return quant, emb_loss, info

    def decode_hog(self, quant, x=None, h=None, w=None):
        tmp_quant = quant 
        quant = self.post_quant_conv_hog(quant)
        if self.hog_use_movq:
            dec = self.decoder_hog(quant, tmp_quant, h, w)
        else:
            dec = self.decoder_hog(quant, None, h, w)
        return dec
    
    def decode_dino(self, quant, x=None, h=None, w=None):
        tmp_quant = quant 
        quant = self.post_quant_conv_dino(quant)
        if self.dino_use_movq:
            dec = self.decoder_dino(quant, tmp_quant, h, w)
        else:
            dec = self.decoder_dino(quant, None, h, w)
        return dec

    def decode_clip(self, quant, x=None, h=None, w=None):
        tmp_quant = quant 
        quant = self.post_quant_conv_clip(quant)
        if self.clip_use_movq:
            dec = self.decoder_clip(quant, tmp_quant, h, w)
        else:
            dec = self.decoder_clip(quant, None, h, w)
        return dec

    def forward(self, input, mask_ratio_override=None):
        b, _, h, w = input.size()
        if self.training:
            quant, diff, info, mask = self.encode(input, mask_ratio_override=mask_ratio_override)
        else:
            quant, diff, info = self.encode(input)
        self.quant = quant
        dec = self.decode(quant, x=input, h=h, w=w)
         
        if self.training:
            if self.aux_hog_decoder:
                dec_hog = self.decode_hog(quant, x=input, h=h, w=w)   
                dec_hog = self.to_pixel_hog(dec_hog)
                z_hog = self.hog_generator(input) 
                if self.aux_loss_mask:
                    hog_rec_loss = F.mse_loss(dec_hog, z_hog, reduction='none')
                    hog_rec_loss = (hog_rec_loss * mask).sum() / mask.sum() / z_hog.size(-1)
                else:
                    hog_rec_loss = F.mse_loss(dec_hog, z_hog)
            else:
                hog_rec_loss = 0.0

            input_rgb = input[:, :3, :, :]
        
            if self.aux_dino_decoder:

                dec_dino = self.decode_dino(quant, x=input_rgb, h=h, w=w)
                dec_dino = self.to_pixel_dino(dec_dino)
                
                rescale_x = self.scale(self.de_scale(input_rgb))
                z_dino = self.repa_model.forward_features(rescale_x)[:, self.repa_model.num_prefix_tokens:]

                z_dino = F.normalize(z_dino, dim=-1)
                dec_dino = F.normalize(dec_dino, dim=-1)

                if self.aux_loss_mask:
                    dino_rec_loss = 1-(dec_dino * z_dino).sum(dim=-1, keepdim=True)
                    dino_rec_loss = (dino_rec_loss * mask).sum() / mask.sum()
                else:
                    dino_rec_loss = 1+mean_flat(-(dec_dino * z_dino).sum(dim=-1))
                    dino_rec_loss = dino_rec_loss.mean()
            else:
                dino_rec_loss = 0.0
            
            if self.aux_clip_decoder:
                
                dec_clip = self.decode_clip(quant, x=input_rgb, h=h, w=w)
                dec_clip = self.to_pixel_clip(dec_clip)
                rescale_x = self.clip_scale(self.clip_de_scale(input_rgb))
                z_clip = self.clip_model.forward_features(rescale_x)[:, self.clip_model.num_prefix_tokens:]
                
                z_clip = F.normalize(z_clip, dim=-1)
                dec_clip = F.normalize(dec_clip, dim=-1)
                
                if self.aux_loss_mask:
                    clip_rec_loss = 1-(dec_clip * z_clip).sum(dim=-1, keepdim=True)
                    clip_rec_loss = (clip_rec_loss * mask).sum() / mask.sum()
                else:
                    clip_rec_loss = 1+mean_flat(-(dec_clip * z_clip).sum(dim=-1))
                    clip_rec_loss = clip_rec_loss.mean()   
            else:
                clip_rec_loss = 0.0
            
            diff += (dino_rec_loss, hog_rec_loss, clip_rec_loss, )


        return dec, diff, info
    
    
    def get_quant_pixel(self):
        
        latent_sequence = self.quant
        B, L, D = latent_sequence.shape
        
        H = W = int(L**0.5)

        
        latent_permuted = latent_sequence.permute(0, 2, 1)
        
        latent_grid = latent_permuted.view(B, D, H, W)
        
        return latent_grid

    def decode_from_pixel(self, latent_grid):

        B, D, H, W = latent_grid.shape
        L = H * W
        
        latent_flattened = latent_grid.view(B, D, L)
        
        latent_sequence = latent_flattened.permute(0, 2, 1)
        
        reconstructed_image = self.decode(latent_sequence)
        
        return reconstructed_image
    
    @torch.no_grad() 
    def encode_to_pixel_grid(self, input_image):

        quant, _, _ = self.encode(input_image)
        latent_sequence = quant
        B, L, D = latent_sequence.shape
        
        H_latent = W_latent = int(L**0.5)

        latent_permuted = latent_sequence.permute(0, 2, 1)
        latent_grid = latent_permuted.view(B, D, H_latent, W_latent)
        
        return latent_grid


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=1, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand

        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta 

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma 
    

def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size//2), bias=bias)


class Upsampler(nn.Sequential):
    def __init__(self, conv, scale, n_feats, bn=False, act=False, bias=True):

        m = []
        if (scale & (scale - 1)) == 0:   
            for _ in range(int(math.log(scale, 2))):
                m.append(conv(n_feats, 4 * n_feats, 3, bias))
                m.append(nn.PixelShuffle(2))
                if bn:
                    m.append(nn.BatchNorm2d(n_feats))
                if act == 'relu':
                    m.append(nn.ReLU(True))
                elif act == 'prelu':
                    m.append(nn.PReLU(n_feats))

        elif scale == 3:
            m.append(conv(n_feats, 9 * n_feats, 3, bias))
            m.append(nn.PixelShuffle(3))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if act == 'relu':
                m.append(nn.ReLU(True))
            elif act == 'prelu':
                m.append(nn.PReLU(n_feats))
        else:
            raise NotImplementedError

        super(Upsampler, self).__init__(*m)


class RPM(nn.Module):
    def __init__(self, in_chans=4, embed_dim=768, patch_size=16, 
                 scale=8, n_feats=64, n_resblocks=16, 
                  conv=default_conv):
        super().__init__()
        
        self.patch_size = (patch_size, patch_size)
        self.embed_dim = embed_dim

        self.intro = nn.Conv2d(in_chans, n_feats, kernel_size=3, padding=1, stride=1, groups=1, bias=True)

        body = [NAFBlock(n_feats, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.) 
                for _ in range(n_resblocks)]
        self.body = nn.Sequential(*body)
        
        self.upsampler = Upsampler(conv, scale, n_feats, act=False)
        self.proj = nn.Conv2d(n_feats, embed_dim, 
                              kernel_size=patch_size, 
                              stride=patch_size)

    def forward(self, x): 
        x = self.intro(x)
        res = self.body(x)
        x = res + x
        x = self.upsampler(x) 
        
        x = self.proj(x) 
        x = x.flatten(2) 
        x = x.transpose(1, 2)
        
        return x






class SRDSSCMaskAEModel(AEModel):
    def __init__(self, config: ModelArgs,
                tags=["arxiv:2502.03444", "image-generation", "1d-tokenizer", "128 tokens", "MAETok"], 
                repo_url="https://github.com/Hhhhhhao/continuous_tokenizer", 
                license="apache-2.0"):
        config.repa = True # for dinov2 decoder
        super().__init__(config)

        if config.sr_enc_type == 'cnn':
            if config.encoder_model == 'llamagen_encoder':
                self.sr_encoder = Encoder(ch_mult=config.encoder_ch_mult, z_channels=config.z_channels, dropout=config.dropout_p)
            else:
                raise NotImplementedError
            self.quant_conv = nn.Conv2d(config.z_channels, config.codebook_embed_dim, 1)
        elif config.sr_enc_type == 'vit':
            self.sr_encoder = TimmViTEncoder(
                in_channels=4, num_latent_tokens=config.num_latent_tokens,
                model_name=config.sr_encoder_model,   #
                model_kwargs={'img_size': config.image_size, 'patch_size': config.enc_patch_size, 'drop_path_rate': config.enc_drop_path_rate},
                pretrained=config.enc_pretrained,
                tuning_method=config.sr_enc_tuning_method,
                tuning_kwargs={'r': 8},
                use_ape=config.use_ape, use_rope=config.use_rope, rope_mixed=config.rope_mixed, rope_theta=config.rope_theta,
                token_drop=config.enc_token_drop,
                token_drop_max=config.enc_token_drop_max,
                base_img_size=config.base_image_size
            )
            try:
                vit_embed_dim = self.sr_encoder.embed_dim 
                vit_patch_size = self.sr_encoder.model.patch_embed.patch_size[0]
                
                cnn_channels = 256#
                num_blocks = 16
                sr_embedder = RPM(
                    in_chans=config.in_channels, 
                    embed_dim=vit_embed_dim, 
                    patch_size=vit_patch_size,
                    n_feats=cnn_channels, 
                    n_resblocks=num_blocks,
                    scale=config.up_scale_factor
                )
                self.sr_encoder.model.patch_embed = sr_embedder

            except AttributeError as e:
                print(f"[DSCMaskAEModel] Warning: Could not replace patch_embed. Error: {e}")
            self.quant_conv = nn.Linear(self.encoder.embed_dim, config.codebook_embed_dim)

        self.aux_loss_mask = config.aux_loss_mask
        
        self.aux_hog_decoder = config.aux_hog_dec
        if self.aux_hog_decoder:
            from .hog import HOGGenerator
            print('Using HOG decoder: ', config.aux_dec_model)
            self.decoder_hog = TimmViTDecoder(
                in_channels=4, 
                num_latent_tokens=config.num_latent_tokens,
                model_name=config.aux_dec_model,
                model_kwargs={'img_size': config.image_size, 'patch_size': config.dec_patch_size, 'drop_path_rate': 0.0, 'latent_dim': config.codebook_embed_dim},
                pretrained=False,
                tuning_method='full',
                tuning_kwargs={'r': 8},
                use_ape=config.use_ape, use_rope=config.use_rope, rope_mixed=config.rope_mixed, rope_theta=config.rope_theta,
                cls_token=config.aux_dec_cls_token,
                codebook_embed_dim=config.codebook_embed_dim,
                to_pixel='identity',
                base_img_size=config.base_image_size
            )
            self.post_quant_conv_hog = nn.Linear(config.codebook_embed_dim, self.decoder_hog.embed_dim)
            self.to_pixel_hog = nn.Linear(self.decoder_hog.embed_dim, 144)
            self.hog_generator = HOGGenerator()
            if 'movq' in config.aux_dec_model:
                self.hog_use_movq = True 
            else:
                self.hog_use_movq = False
        
        self.aux_dino_decoder = config.aux_dino_dec
        if self.aux_dino_decoder:
            print('Using DINO decoder: ', config.aux_dec_model)
            self.decoder_dino = TimmViTDecoder(
                in_channels=4, 
                num_latent_tokens=config.num_latent_tokens,
                model_name=config.aux_dec_model,
                model_kwargs={'img_size': self.repa_model.img_size, 'patch_size': self.repa_model.patch_size, 'drop_path_rate': 0.0, 'latent_dim': config.codebook_embed_dim},
                pretrained=False,
                tuning_method='full',
                tuning_kwargs={'r': 8},
                use_ape=config.use_ape, use_rope=config.use_rope, rope_mixed=config.rope_mixed, rope_theta=config.rope_theta,
                cls_token=config.aux_dec_cls_token,
                codebook_embed_dim=config.codebook_embed_dim,
                to_pixel='identity',
                base_img_size=config.base_image_size
            )
            self.post_quant_conv_dino = nn.Linear(config.codebook_embed_dim, self.decoder_dino.embed_dim)
            self.to_pixel_dino = nn.Linear(self.decoder_dino.embed_dim, self.repa_model.embed_dim)
            if 'movq' in config.aux_dec_model:
                self.dino_use_movq = True 
            else:
                self.dino_use_movq = False
        
        self.aux_clip_decoder = config.aux_clip_dec
        if self.aux_clip_decoder:
            self.clip_model = create_model('vit_so400m_patch14_siglip_gap_224', pretrained=True, img_size=config.image_size, patch_size=config.repa_patch_size)
            for param in self.clip_model.parameters():
                param.requires_grad = False
            self.clip_model.dynamic_img_size = True
            self.clip_model.eval()
            from .lpips.lpips_timm import Normalize, Denormalize
            self.clip_de_scale = Denormalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            self.clip_scale = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            
            print('Using CLIP decoder: ', config.aux_dec_model)
            self.decoder_clip = TimmViTDecoder(
                in_channels=4, 
                num_latent_tokens=config.num_latent_tokens,
                model_name=config.aux_dec_model,
                model_kwargs={'img_size': self.clip_model.img_size, 'patch_size': self.clip_model.patch_size, 'drop_path_rate': 0.0, 'latent_dim': config.codebook_embed_dim},
                pretrained=False,
                tuning_method='full',
                tuning_kwargs={'r': 8},
                use_ape=config.use_ape, use_rope=config.use_rope, rope_mixed=config.rope_mixed, rope_theta=config.rope_theta,
                cls_token=config.aux_dec_cls_token,
                codebook_embed_dim=config.codebook_embed_dim,
                to_pixel='identity',
                base_img_size=config.base_image_size
            )
            self.post_quant_conv_clip = nn.Linear(config.codebook_embed_dim, self.decoder_clip.embed_dim)
            self.to_pixel_clip = nn.Linear(self.decoder_clip.embed_dim, self.clip_model.embed_dim)
            if 'movq' in config.aux_dec_model:
                self.clip_use_movq = True 
            else:
                self.clip_use_movq = False

        def disable_inplace_recursively(module: nn.Module):
            if hasattr(module, 'inplace'):
                module.inplace = False
            
            for child in module.children():
                disable_inplace_recursively(child)
        
        disable_inplace_recursively(self)
        print("All in-place activations have been disabled.")


    def encode(self, x, use_masking=True, mask_ratio_override=None):
        
        h = self.encoder(x)
        if self.training and use_masking:
            h, mask, tokens = self.encoder(x, return_mask=True)
        else:
            h, tokens = self.encoder(x)
            mask = None
        quant = self.quant_conv(h)
        emb_loss = (torch.tensor(0.), torch.tensor(0.), torch.tensor(0.), torch.tensor(0.))
        info = None
        if self.training:
            return quant, emb_loss, info, mask, tokens
        else:
            return quant, emb_loss, info, tokens

    def sr_encode(self, x, use_masking=True, mask_ratio_override=None):
        
        h = self.sr_encoder(x)
        if self.training and use_masking:
            h, mask,tokens = self.sr_encoder(x, return_mask=True)
        else:
            h,tokens = self.sr_encoder(x)
            mask = None
        quant = self.quant_conv(h)
        emb_loss = (torch.tensor(0.), torch.tensor(0.), torch.tensor(0.), torch.tensor(0.))
        info = None
        if self.training:
            return quant, emb_loss, info, mask, tokens
        else:
            return quant, emb_loss, info, tokens

    def decode_hog(self, quant, x=None, h=None, w=None):
        tmp_quant = quant 
        quant = self.post_quant_conv_hog(quant)
        if self.hog_use_movq:
            dec = self.decoder_hog(quant, tmp_quant, h, w)
        else:
            dec = self.decoder_hog(quant, None, h, w)
        return dec
    
    def decode_dino(self, quant, x=None, h=None, w=None):
        tmp_quant = quant 
        quant = self.post_quant_conv_dino(quant)
        if self.dino_use_movq:
            dec = self.decoder_dino(quant, tmp_quant, h, w)
        else:
            dec = self.decoder_dino(quant, None, h, w)
        return dec

    def decode_clip(self, quant, x=None, h=None, w=None):
        tmp_quant = quant 
        quant = self.post_quant_conv_clip(quant)
        if self.clip_use_movq:
            dec = self.decoder_clip(quant, tmp_quant, h, w)
        else:
            dec = self.decoder_clip(quant, None, h, w)
        return dec

    def forward(self, input, lr_img, mask_ratio_override=None):
        b, _, h, w = input.size()
        if self.training:
            quant, diff, info, mask,tokens = self.encode(input, mask_ratio_override=mask_ratio_override)
            sr_quant, sr_diff, sr_info, sr_mask, sr_tokens = self.sr_encode(lr_img, mask_ratio_override=mask_ratio_override)
        else:
            quant, diff, info, tokens = self.encode(input)
            sr_quant, sr_diff, sr_info,sr_tokens = self.sr_encode(lr_img)
        self.quant = quant
        self.sr_quant = sr_quant
        dec = self.decode(quant, x=input, h=h, w=w)
        sr_dec = self.decode(sr_quant, x=lr_img, h=h, w=w)
         
        if self.training:
            if self.aux_hog_decoder:
                dec_hog = self.decode_hog(quant, x=input, h=h, w=w)   
                dec_hog = self.to_pixel_hog(dec_hog)
                z_hog = self.hog_generator(input) 
                if self.aux_loss_mask:
                    hog_rec_loss = F.mse_loss(dec_hog, z_hog, reduction='none')
                    hog_rec_loss = (hog_rec_loss * mask).sum() / mask.sum() / z_hog.size(-1)
                else:
                    hog_rec_loss = F.mse_loss(dec_hog, z_hog)
            else:
                hog_rec_loss = 0.0

            input_rgb = input[:, :3, :, :]
        
            if self.aux_dino_decoder:

                dec_dino = self.decode_dino(quant, x=input_rgb, h=h, w=w)
                dec_dino = self.to_pixel_dino(dec_dino)
                
                rescale_x = self.scale(self.de_scale(input_rgb))
                z_dino = self.repa_model.forward_features(rescale_x)[:, self.repa_model.num_prefix_tokens:]

                z_dino = F.normalize(z_dino, dim=-1)
                dec_dino = F.normalize(dec_dino, dim=-1)

                if self.aux_loss_mask:
                    dino_rec_loss = 1-(dec_dino * z_dino).sum(dim=-1, keepdim=True)
                    dino_rec_loss = (dino_rec_loss * mask).sum() / mask.sum()
                else:
                    dino_rec_loss = 1+mean_flat(-(dec_dino * z_dino).sum(dim=-1))
                    dino_rec_loss = dino_rec_loss.mean()
            else:
                dino_rec_loss = 0.0
            
            if self.aux_clip_decoder:
                
                dec_clip = self.decode_clip(quant, x=input_rgb, h=h, w=w)
                dec_clip = self.to_pixel_clip(dec_clip)
                rescale_x = self.clip_scale(self.clip_de_scale(input_rgb))
                z_clip = self.clip_model.forward_features(rescale_x)[:, self.clip_model.num_prefix_tokens:]
                
                z_clip = F.normalize(z_clip, dim=-1)
                dec_clip = F.normalize(dec_clip, dim=-1)
                
                if self.aux_loss_mask:
                    clip_rec_loss = 1-(dec_clip * z_clip).sum(dim=-1, keepdim=True)
                    clip_rec_loss = (clip_rec_loss * mask).sum() / mask.sum()
                else:
                    clip_rec_loss = 1+mean_flat(-(dec_clip * z_clip).sum(dim=-1))
                    clip_rec_loss = clip_rec_loss.mean()   
            else:
                clip_rec_loss = 0.0
            
            diff += (dino_rec_loss, hog_rec_loss, clip_rec_loss, )


        return dec, diff, info, sr_dec, quant, sr_quant,tokens,sr_tokens
    
    
    def get_quant_pixel(self):
        
        latent_sequence = self.quant
        B, L, D = latent_sequence.shape
        
        H = W = int(L**0.5)

        latent_permuted = latent_sequence.permute(0, 2, 1)
        
        latent_grid = latent_permuted.view(B, D, H, W)
        
        return latent_grid

    def decode_from_pixel(self, latent_grid):
        B, D, H, W = latent_grid.shape
        L = H * W
        
        latent_flattened = latent_grid.view(B, D, L)
        
        latent_sequence = latent_flattened.permute(0, 2, 1)

        reconstructed_image = self.decode(latent_sequence)
        
        return reconstructed_image
    
    @torch.no_grad() 
    def encode_to_pixel_grid(self, input_image, is_hr=True):
        if(is_hr):
            quant, _, _,_ = self.encode(input_image)
        else:
            quant, _, _,_ = self.sr_encode(input_image)

        latent_sequence = quant
        B, L, D = latent_sequence.shape
        
        H_latent = W_latent = int(L**0.5)

        latent_permuted = latent_sequence.permute(0, 2, 1)
        
        latent_grid = latent_permuted.view(B, D, H_latent, W_latent)
        
        return latent_grid




def VQ_8(**kwargs):
    model_args_fields = {f.name for f in dataclasses.fields(ModelArgs)}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in model_args_fields}
    return VQModel(ModelArgs(encoder_ch_mult=[1, 2, 2, 4], decoder_ch_mult=[1, 2, 2, 4], **filtered_kwargs))

def VQ_16(**kwargs):
    model_args_fields = {f.name for f in dataclasses.fields(ModelArgs)}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in model_args_fields}
    return VQModel(ModelArgs(encoder_ch_mult=[1, 1, 2, 2, 4], decoder_ch_mult=[1, 1, 2, 2, 4], **filtered_kwargs))

def KL_8(**kwargs):
    model_args_fields = {f.name for f in dataclasses.fields(ModelArgs)}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in model_args_fields}
    return KLModel(ModelArgs(encoder_ch_mult=[1, 2, 2, 4], decoder_ch_mult=[1, 2, 2, 4], **filtered_kwargs))

def KL_16(**kwargs):
    model_args_fields = {f.name for f in dataclasses.fields(ModelArgs)}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in model_args_fields}
    return KLModel(ModelArgs(encoder_ch_mult=[1, 1, 2, 2, 4], decoder_ch_mult=[1, 1, 2, 2, 4], **filtered_kwargs))

def AE_16(**kwargs):
    model_args_fields = {f.name for f in dataclasses.fields(ModelArgs)}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in model_args_fields}
    return AEModel(ModelArgs(encoder_ch_mult=[1, 1, 2, 2, 4], decoder_ch_mult=[1, 1, 2, 2, 4], **filtered_kwargs))

def MaskAE_16(**kwargs):
    model_args_fields = {f.name for f in dataclasses.fields(ModelArgs)}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in model_args_fields}
    return MaskAEModel(ModelArgs(encoder_ch_mult=[1, 1, 2, 2, 4], decoder_ch_mult=[1, 1, 2, 2, 4], **filtered_kwargs))

def SRDSSCMaskAE_16(**kwargs):
    model_args_fields = {f.name for f in dataclasses.fields(ModelArgs)}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in model_args_fields}
    return SRDSSCMaskAEModel(ModelArgs(encoder_ch_mult=[1, 1, 2, 2, 4], decoder_ch_mult=[1, 1, 2, 2, 4], **filtered_kwargs))


def SoftVQ(**kwargs):
    model_args_fields = {f.name for f in dataclasses.fields(ModelArgs)}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in model_args_fields}
    return SoftVQModel(ModelArgs(encoder_ch_mult=[1, 1, 2, 2, 4], decoder_ch_mult=[1, 1, 2, 2, 4], **filtered_kwargs))


VQ_models = {
    'AE-16': AE_16,
    'MaskAE-16': MaskAE_16,
    'VQ-16': VQ_16, 'VQ-8': VQ_8,
    'KL-16': KL_16, 'KL-8': KL_8,
    'SoftVQ': SoftVQ,'SRDSSCMaskAE-16': SRDSSCMaskAE_16
    }



if __name__ == '__main__':

    model = MaskAE_16()
    model.train()
    model = model.cuda()
    
    x = torch.randn(1, 3, 256, 256).cuda()
    
    y, _, info = model(x)
    
    latent_tensor = model.quant
    latent_pixel = model.get_quant_pixel()
    
    print("--- Latent Space Info ---")
    print("Latent Space Shape", latent_tensor.shape)
    print("Latent Space Pixel Shape", latent_pixel.shape)
    print("-------------------------")