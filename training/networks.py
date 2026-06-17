#AnchorDiT Architecture

import numpy as np
import torch
from torch_utils import persistence
from torch.nn.functional import silu
import torch.nn.functional as F 
import torch.nn as nn
import math
from timm.models.vision_transformer import Mlp


try:
    from flash_attn import flash_attn_qkvpacked_func    # qkv: BL3Hc, ret: BLHcq
except:
    flash_attn_qkvpacked_func = None


#----------------------------------------------------------------------------
# Unified routine for initializing weights and biases.

def weight_init(shape, mode, fan_in, fan_out):
    if mode == 'xavier_uniform': return np.sqrt(6 / (fan_in + fan_out)) * (torch.rand(*shape) * 2 - 1)
    if mode == 'xavier_normal':  return np.sqrt(2 / (fan_in + fan_out)) * torch.randn(*shape)
    if mode == 'kaiming_uniform': return np.sqrt(3 / fan_in) * (torch.rand(*shape) * 2 - 1)
    if mode == 'kaiming_normal':  return np.sqrt(1 / fan_in) * torch.randn(*shape)
    raise ValueError(f'Invalid init mode "{mode}"')


class VisionRotaryEmbeddingFast(nn.Module):
    def __init__(self, dim, pt_seq_len=16, ft_seq_len=None, custom_freqs=None, freqs_for='pixel', theta=10000, scale=1.0):
        super().__init__()
        self.dim = dim 
        self.theta = theta
        self.scale = scale
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("freqs", freqs)
        self.cache = {}

    def forward(self, x):
        seq_len = x.shape[1]
        
        if seq_len in self.cache:
            return self.cache[seq_len]

        grid_size = int(math.sqrt(seq_len))
        
        t = torch.arange(grid_size, device=x.device, dtype=torch.float32)
        freqs = self.freqs
        
        freqs_h = torch.einsum('i,j->ij', t, freqs)
        freqs_w = torch.einsum('i,j->ij', t, freqs)
        
        emb_h = freqs_h.view(grid_size, 1, -1).repeat(1, grid_size, 1)
        emb_w = freqs_w.view(1, grid_size, -1).repeat(grid_size, 1, 1)
        
        emb_h = torch.cat((emb_h, emb_h), dim=-1) 
        emb_w = torch.cat((emb_w, emb_w), dim=-1) 

        emb_h = emb_h.flatten(0, 1) 
        emb_w = emb_w.flatten(0, 1)
        
        cos_h, sin_h = emb_h.cos(), emb_h.sin()
        cos_w, sin_w = emb_w.cos(), emb_w.sin()
        
        cache_item = (
            cos_h.unsqueeze(0).unsqueeze(2), sin_h.unsqueeze(0).unsqueeze(2),
            cos_w.unsqueeze(0).unsqueeze(2), sin_w.unsqueeze(0).unsqueeze(2)
        )
        
        cache_item = tuple(t.to(x.dtype) for t in cache_item)
        self.cache[seq_len] = cache_item
        return cache_item

def apply_rotary_pos_emb(x, rope_cache):
    cos_h, sin_h, cos_w, sin_w = rope_cache
    
    d = x.shape[-1]
    x_h, x_w = x.chunk(2, dim=-1)
    
    def rotate_half(y):
        y1, y2 = y.chunk(2, dim=-1)
        return torch.cat((-y2, y1), dim=-1)

    out_h = x_h * cos_h + rotate_half(x_h) * sin_h
    out_w = x_w * cos_w + rotate_half(x_w) * sin_w
    
    return torch.cat((out_h, out_w), dim=-1)


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings

class Attention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
            use_gated_attention: bool = True,   
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.fused_attn = False 
        self.flash_attn = True 

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_gated_attention = use_gated_attention

        if self.use_gated_attention:
            self.gate_proj = nn.Linear(dim, num_heads, bias=False)

    def forward(self, x, rope_cos_sin=None):
        B, N, C = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if rope_cos_sin is not None:
            q = apply_rotary_pos_emb(q, rope_cos_sin)
            k = apply_rotary_pos_emb(k, rope_cos_sin)

        if self.flash_attn and flash_attn_qkvpacked_func is not None and q.is_cuda:
            from flash_attn import flash_attn_func
            x = flash_attn_func(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                softmax_scale=None,
                causal=False
            ) 
        elif self.fused_attn:
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
            x = x.transpose(1, 2)
        else:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            q = q * self.scale
            attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v
            x = x.transpose(1, 2) 

        if self.use_gated_attention:

            gate_logits = self.gate_proj(x.reshape(B, N, C))
            gate = torch.sigmoid(gate_logits).unsqueeze(-1)
            x = x * gate  

        x = x.reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
    

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return x * self.weight

class LocalityEnhancedSwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features, drop=0.):
        super().__init__()
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(in_features, hidden_features)
        
        self.dwconv = nn.Conv2d(
            hidden_features, hidden_features, 
            kernel_size=3, padding=1, groups=hidden_features, bias=True,
            padding_mode='replicate'
        )
        
        self.w3 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x1 = self.w1(x)
        x2 = self.w2(x)
        
        B, L, C = x1.shape
        x1 = x1.transpose(1, 2).view(B, C, H, W)
        
        x1 = self.dwconv(x1)
        x1 = x1.flatten(2).transpose(1, 2)

        hidden = F.silu(x1) * x2
        return self.drop(self.w3(hidden))


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, context):
        B, N, C = x.shape
        _, L, _ = context.shape

        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv(context).reshape(B, L, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x



class SR_DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)

        self.norm_cross = RMSNorm(hidden_size)
        self.cross_attn = CrossAttention(hidden_size, num_heads=num_heads, qkv_bias=True)
        
        self.norm2 = RMSNorm(hidden_size)

        mlp_hidden_dim = int(hidden_size * mlp_ratio * 2 / 3) 
        self.mlp = LocalityEnhancedSwiGLU(hidden_size, mlp_hidden_dim)
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, context, rope_cos_sin=None):
        B, L, D = x.shape
        H = W = int(math.sqrt(L))
        
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)

        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa),
            rope_cos_sin=rope_cos_sin
        )

        x = x + self.cross_attn(self.norm_cross(x), context)
        
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp), 
            H, W
        )
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class LightDiT(nn.Module):
    def __init__(
        self,
        input_size,                 
        in_channels,               
        cond_channels,
        out_channels,              
        num_classes,              
        hidden_size=256,            
        depth=6,                  
        num_heads=4,               
        mlp_ratio=4.0,             
        class_dropout_prob=0.1,     
        **kwargs                    
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.x_embedder = nn.Linear(in_channels, hidden_size)
        self.condition_proj = nn.Linear(cond_channels, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, input_size, hidden_size), requires_grad=False)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob) if num_classes > 0 else None
        head_dim = hidden_size // num_heads
        self.rope = VisionRotaryEmbeddingFast(
            dim=head_dim // 2, 
            pt_seq_len=input_size, 
            freqs_for='pixel'
        )
        self.blocks = nn.ModuleList([
            SR_DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size=1, out_channels=self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        grid_size = int(self.pos_embed.shape[1] ** 0.5) # e.g., 16
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid_size)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.bias, 0)

        if self.y_embedder is not None:
            nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, t, y, lr_image=None):
        
        x = self.x_embedder(x) + self.pos_embed  
        t = self.t_embedder(t) 
        
        if self.y_embedder is not None:
            y = self.y_embedder(y, self.training) 
            c = t + y 
        else:
            c = t 

        if lr_image is not None:
            context = self.condition_proj(lr_image) 
        else:
            context = torch.zeros_like(x)
        rope_cos_sin = self.rope(x)

        for block in self.blocks:
            x = block(x, c, context, rope_cos_sin) 
        
        x = self.final_layer(x, c) 
        
        return x
    

@persistence.persistent_class
class DiTECMPrecond(torch.nn.Module):
    def __init__(self,
        sequence_length,
        embed_dim,
        cond_embed_dim  = 0,
        label_dim       = 0,
        use_fp16        = False,
        sigma_min       = 0.003,
        sigma_max       = float('inf'), 
        sigma_data      = 0.2972,   
        model_type      = 'LightDiT', 
        **model_kwargs,  
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.embed_dim = embed_dim
        self.cond_embed_dim = cond_embed_dim
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        dit_in_dim = embed_dim + cond_embed_dim
        dit_out_dim = embed_dim
        
        self.model = globals()[model_type](
            input_size=sequence_length,
            in_channels=dit_in_dim, 
            out_channels=dit_out_dim, 
            cond_channels=cond_embed_dim,
            num_classes=label_dim, 
            **model_kwargs
        )

    def forward(self, x, sigma, class_labels=None, force_fp32=False, lr_image=None, **model_kwargs):
        x = x.to(torch.float32)
        
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1) 
        
        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32).reshape(-1, self.label_dim)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32
            
        if self.training:
            c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
            c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        else:
            c_skip = self.sigma_data ** 2 / ((sigma - self.sigma_min) ** 2 + self.sigma_data ** 2)
            c_out = (sigma - self.sigma_min) * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        
        c_noise = sigma.log() / 4  
        scaled_x = c_in * x

        if lr_image is None:
            if self.cond_embed_dim > 0:
                zeros_cond = torch.zeros(
                    scaled_x.shape[0], 
                    self.sequence_length, 
                    self.cond_embed_dim, 
                    device=scaled_x.device, 
                    dtype=scaled_x.dtype
                )
                model_input = torch.cat([scaled_x, zeros_cond], dim=-1)
            else:
                model_input = scaled_x
        else:
            model_input = torch.cat([scaled_x, lr_image.to(scaled_x.dtype)], dim=-1)

        F_x = self.model(
            model_input.to(dtype), 
            c_noise.flatten(),
            y=class_labels,
            lr_image=lr_image.to(scaled_x.dtype),
            **model_kwargs
        )
        
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)