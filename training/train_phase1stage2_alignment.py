"""
Phase 1 Stage 2: Trains the student encoder using LR and HR data. It utilizes the Restorative Patchify Module (RPM) and hierarchical constraints (Sinkhorn and Contrastive) to align the student encoder to the HR prior, establishing a unified sensor-invariant latent space.
"""
from torch.utils.data.distributed import DistributedSampler
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from copy import deepcopy
import os
import sys
import argparse
import wandb
import time
import yaml
from glob import glob
from timm.scheduler import create_scheduler_v2 as create_scheduler

from tqdm import tqdm

import sys
import traceback
import torch.distributed as dist

def rank_print(*args, **kwargs):
    if dist.is_initialized():
        rank = dist.get_rank()
        print(f"[Rank {rank}]", *args, **kwargs)
    else:
        print(*args, **kwargs)

def safe_main(main_func, args):
    try:
        main_func(args)
    except Exception as e:
        if dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = 0
        print(f"\n\n{'='*60}\n❌ Exception on Rank {rank}:\n{traceback.format_exc()}\n{'='*60}\n\n", file=sys.stderr)
        sys.stderr.flush()
        if dist.is_initialized():
            dist.destroy_process_group()
        raise e


sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
torch.backends.cuda.matmul.allow_tf32 = True 
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

import dnnlib 
from modelling.tokenizer import VQ_models
from training.losses.vq_loss_2 import VQLoss
from utils.logger_func import create_logger
from utils.distributed import init_distributed_mode
from utils.ema import update_ema, requires_grad
from utils.misc import str2bool, manage_checkpoints, load_model_state_dict
from utils.optim import param_groups_weight_decay

import inspect 
from modelling.tokenizer import ModelArgs
import dataclasses
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from geomloss import SamplesLoss

class SinkhornPatchNCELoss(nn.Module):
    def __init__(self, temperature=0.1, lambda_sink=0.1, sinkhorn_iters=10, epsilon=0.10):
        super().__init__()
        self.temperature = temperature
        self.lambda_sink = lambda_sink
        self.sinkhorn_iters = sinkhorn_iters
        self.epsilon = epsilon
        self.criterion = nn.CrossEntropyLoss(reduction='mean')
        self.sinkhorn_loss_fn = SamplesLoss(
            loss="sinkhorn", 
            p=2, 
            blur=epsilon, 
            backend="tensorized" 
        )

    def forward(self, z_hr, z_lr):
        b, n, d = z_lr.shape
        z_lr_norm = F.normalize(z_lr, p=2, dim=-1, eps=1e-6)
        z_hr_norm = F.normalize(z_hr, p=2, dim=-1, eps=1e-6) 

        logits = torch.bmm(z_lr_norm, z_hr_norm.transpose(1, 2)) / self.temperature
        logits = logits.clamp(min=-20.0, max=20.0)
        labels = torch.arange(n, device=z_hr.device).unsqueeze(0).expand(b, -1)
        loss_nce = self.criterion(logits.reshape(b*n, n), labels.reshape(b*n))

        loss_sink_batch = self.sinkhorn_loss_fn(z_lr, z_hr.detach())
        loss_sink = loss_sink_batch.mean()
        total_loss = loss_nce + self.lambda_sink * loss_sink
        
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print("[Warning] NaN detected in HybridManifoldLoss. Resetting to 0.")
            total_loss = torch.zeros_like(total_loss)
            
        return total_loss

    @staticmethod
    def _cost_matrix_euclidean(x, y):
        x_norm = (x ** 2).sum(1).unsqueeze(1)
        y_norm = (y ** 2).sum(1).unsqueeze(0)
        dist2 = x_norm + y_norm - 2.0 * torch.mm(x, y.t())
        return F.relu(dist2) 

    def _sinkhorn_stable(self, cost):
        n = cost.size(0)
        log_mu = -torch.log(torch.tensor(n, dtype=cost.dtype, device=cost.device))
        log_nu = -torch.log(torch.tensor(n, dtype=cost.dtype, device=cost.device))

        log_K = -cost / self.epsilon
        log_u = torch.zeros_like(log_mu)
        log_v = torch.zeros_like(log_nu)

        for _ in range(self.sinkhorn_iters):
            log_u = log_mu - torch.logsumexp(log_K + log_v.unsqueeze(0), dim=1)
            log_v = log_nu - torch.logsumexp(log_K.transpose(0, 1) + log_u.unsqueeze(0), dim=1)
        T = (log_u.unsqueeze(1) + log_K + log_v.unsqueeze(0)).exp()
            
        sinkhorn_dist = torch.sum(T * cost)
        return sinkhorn_dist



def disable_all_inplace_activations(module: nn.Module):
    for m in module.modules():
        if hasattr(m, 'inplace'):
            m.inplace = False

import torchvision
from torchvision.utils import make_grid
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_sk

def calculate_batch_psnr(hr_imgs, recons_hr):
    if hr_imgs.dtype != torch.float32:
        hr_imgs = hr_imgs.float()
    if recons_hr.dtype != torch.float32:
        recons_hr = recons_hr.float()
    
    hr_imgs_np = (hr_imgs * 0.5 + 0.5).clamp(0, 1).detach().cpu().numpy()
    recons_hr_np = (recons_hr * 0.5 + 0.5).clamp(0, 1).detach().cpu().numpy()
    
    psnr_values = []
    for i in range(hr_imgs.size(0)):
        hr_img = np.transpose(hr_imgs_np[i], (1, 2, 0))
        recons_img = np.transpose(recons_hr_np[i], (1, 2, 0))
        psnr_val = psnr_sk(hr_img, recons_img, data_range=1.0)
        psnr_values.append(psnr_val)
    
    return np.mean(psnr_values)

from lpips import LPIPS
from torchmetrics import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
def freeze_decoder_components(model: nn.Module):
    raw_model = model.module if hasattr(model, 'module') else model
    
    frozen_params_count = 0
    frozen_params_names = []
    components_to_process = [
        'projection',
        'quant_conv',
        'decoder',
        'encoder',           # HR Encoder
        'post_quant_conv',
        'to_pixel',
        'decoder_hog', 'post_quant_conv_hog', 'to_pixel_hog',
        'decoder_dino', 'post_quant_conv_dino', 'to_pixel_dino',
        'decoder_clip', 'post_quant_conv_clip', 'to_pixel_clip',
    ]

    if dist.get_rank() == 0:
        print("\n--- Configuring Model Freezing (Target: Only train sr_encoder.patch_embed) ---")

    for component_name in components_to_process:
        if hasattr(raw_model, component_name):
            module = getattr(raw_model, component_name)
            
            if isinstance(module, nn.Module):
                for name, param in module.named_parameters():
                    is_target_param = False
                    
                    if component_name == 'sr_encoder':
                        if 'patch_embed' not in name:
                            is_target_param = True
                    
                    
                    if is_target_param:
                        param.requires_grad = True
  
                    else:
                        if param.requires_grad: 
                            param.requires_grad = False
                            frozen_params_count += param.numel()
                            frozen_params_names.append(f"{component_name}.{name}")

    if dist.get_rank() == 0:
        if frozen_params_count > 0:
            print(f"Successfully froze {frozen_params_count:,} parameters in specified components.")
            print("First ~5 frozen parameter names:")
            for name in frozen_params_names[:5]:
                print(f"    * {name}")
        else:
            print("Warning: No parameters were frozen. Check component names and model structure.")
            
        print("Verifying trainable parameters (Should only be sr_encoder.model.patch_embed...):")
        trainable_params = [n for n, p in raw_model.named_parameters() if p.requires_grad]
        for n in trainable_params[:10]:
            print(f"  - {n}")
        if len(trainable_params) > 10:
            print(f"  ... and {len(trainable_params) - 10} more.")
        print("------------------------------------------------------------------\n")


@torch.no_grad()
def evaluate_batch(recon_images, hr_images, device):
    hr_mean = torch.tensor([0.16890605, 0.18224457, 0.19438939, 0.4016932], dtype=torch.float32, device=device).view(1, 4, 1, 1)
    hr_std = torch.tensor([0.06145969, 0.0790754, 0.10066137, 0.20581774], dtype=torch.float32, device=device).view(1, 4, 1, 1)
    recon_images = recon_images.to(torch.float32)
    hr_images = hr_images.to(torch.float32)

    recon_images_01 = (recon_images * hr_std + hr_mean).clamp(0, 1)
    hr_images_01 = (hr_images * hr_std + hr_mean).clamp(0, 1)

    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    
    batch_psnr = psnr_metric(recon_images_01, hr_images_01)
    batch_ssim = ssim_metric(recon_images_01, hr_images_01)

    lpips_metric = LPIPS(net='alex').to(device)  

    recon_lpips_input = (recon_images_01[:, :3, :, :] * 2.0 - 1.0).clamp(-1, 1)
    hr_lpips_input = (hr_images_01[:, :3, :, :] * 2.0 - 1.0).clamp(-1, 1)
    recon_rgb = recon_lpips_input[:, [2, 1, 0], :, :]
    hr_rgb = hr_lpips_input[:, [2, 1, 0], :, :]

    batch_lpips = lpips_metric(recon_rgb, hr_rgb)

    return {
        'psnr': batch_psnr.item(),
        'ssim': batch_ssim.item(),
        'lpips': batch_lpips.mean().item()
    }



@torch.no_grad()
def run_validation(model, val_loader, device, ptdtype, args, logger):

    model.eval()
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    from lpips import LPIPS

    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_metric = LPIPS(net='alex').to(device)

    hr_mean = torch.tensor([0.16890605, 0.18224457, 0.19438939, 0.4016932],
                           dtype=torch.float32, device=device).view(1, 4, 1, 1)
    hr_std = torch.tensor([0.06145969, 0.0790754, 0.10066137, 0.20581774],
                          dtype=torch.float32, device=device).view(1, 4, 1, 1) ##Statistics calculated from the dataset

    psnr_scores, ssim_scores, lpips_scores = [], [], []
    psnr_scores_sr, ssim_scores_sr, lpips_scores_sr = [], [], []
    saved_val_vis = False

    from tqdm import tqdm
    for batch_id, batch in enumerate(tqdm(val_loader, desc="Validating", leave=False)):
        hr_imgs, lr_imgs = batch
        hr_imgs = hr_imgs.to(device, non_blocking=True, dtype=ptdtype)
        lr_imgs = lr_imgs.to(device, non_blocking=True, dtype=ptdtype)

        with torch.cuda.amp.autocast(dtype=ptdtype, enabled=(args.mixed_precision != 'none')):
            recons_hr, _, _, sr_hr, _, _, _, _ = model(hr_imgs, lr_imgs)

        if (not saved_val_vis) and getattr(args, "global_rank", 0) == 0:
            saved_val_vis = True

            raw_model = model.module if hasattr(model, "module") else model
            raw_model.eval()

            hr_vis = hr_imgs[:8]
            lr_vis = lr_imgs[:8]

            with torch.cuda.amp.autocast(dtype=ptdtype, enabled=(args.mixed_precision != 'none')):
                recons_vis, _, _, sr_vis, _, _, _, _ = raw_model(hr_vis, lr_vis)

            save_training_visualization(
                raw_model,
                hr_vis,
                recons_vis,
                sr_vis,
                lr_vis,
                batch_id + 1,
                f"{args.results_dir}/{args.exp_name}/val_vis",
                device
            )

            logger.info(f"[Validation] Saved visual comparison images at batch {batch_id+1}")

        recon_images_01 = (recons_hr * hr_std + hr_mean).clamp(0, 1)
        sr_images_01 = (sr_hr * hr_std + hr_mean).clamp(0, 1)
        hr_images_01 = (hr_imgs * hr_std + hr_mean).clamp(0, 1)


        batch_psnr = psnr_metric(recon_images_01, hr_images_01)
        batch_ssim = ssim_metric(recon_images_01, hr_images_01)
        batch_psnr_sr = psnr_metric(sr_images_01, hr_images_01)
        batch_ssim_sr = ssim_metric(sr_images_01, hr_images_01)

        recon_lpips_input = (recon_images_01[:, :3] * 2.0 - 1.0).clamp(-1, 1)
        hr_lpips_input = (hr_images_01[:, :3] * 2.0 - 1.0).clamp(-1, 1)
        sr_lpips_input = (sr_images_01[:, :3] * 2.0 - 1.0).clamp(-1, 1)
        recon_rgb = recon_lpips_input[:, [2, 1, 0]]
        sr_rgb = sr_lpips_input[:, [2, 1, 0]]
        hr_rgb = hr_lpips_input[:, [2, 1, 0]]
        batch_lpips = lpips_metric(recon_rgb, hr_rgb)
        batch_lpips_sr = lpips_metric(sr_rgb, hr_rgb)

        psnr_scores.append(batch_psnr.item())
        ssim_scores.append(batch_ssim.item())
        lpips_scores.append(batch_lpips.mean().item())
        psnr_scores_sr.append(batch_psnr_sr.item())
        ssim_scores_sr.append(batch_ssim_sr.item())
        lpips_scores_sr.append(batch_lpips_sr.mean().item())


    avg_psnr = sum(psnr_scores) / len(psnr_scores)
    avg_ssim = sum(ssim_scores) / len(ssim_scores)
    avg_lpips = sum(lpips_scores) / len(lpips_scores)

    avg_psnr_sr = sum(psnr_scores_sr) / len(psnr_scores_sr)
    avg_ssim_sr = sum(ssim_scores_sr) / len(ssim_scores_sr)
    avg_lpips_sr = sum(lpips_scores_sr) / len(lpips_scores_sr)

    model.train()

    logger.info(f"[Validation] PSNR={avg_psnr:.2f}, SSIM={avg_ssim:.4f}, LPIPS={avg_lpips:.4f}")
    logger.info(f"[Validation]PSNR_sr={avg_psnr_sr:.2f}, SSIM_sr={avg_ssim_sr:.4f}, LPIPS_sr={avg_lpips_sr:.4f}")

    return avg_psnr, avg_ssim, avg_lpips


import torch
import torchvision
from torchvision.utils import make_grid
import os
import numpy as np
import matplotlib.cm as cm
import io
from PIL import Image
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor
import matplotlib.pyplot as plt 

@torch.no_grad()
def create_colorbar_tensor(vmin, vmax, height=300, width=50, cmap_name='jet'):

    fig, ax = plt.subplots(figsize=(1.5, 5))
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(cmap=cmap_name, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax, orientation='vertical')
    cbar.set_label('Absolute Error', rotation=270, labelpad=15)
    
    buf = io.BytesIO()
    fig.savefig(buf, format='PNG', bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    
    img = Image.open(buf).convert('RGB')
    tensor = to_tensor(img)
    return tensor

@torch.no_grad()
def save_training_visualization(model, hr_imgs, recons_hr, sr_hr, lr_imgs, step, results_dir, device, epsilon=1e-6):
    vis_dir = os.path.join(results_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    hr_imgs = hr_imgs.float().detach()
    recons_hr = recons_hr.float().detach()
    sr_hr = sr_hr.float().detach()
    lr_imgs = lr_imgs.float().detach() 

    hr_imgs_rgb = hr_imgs[:, :3]
    recons_hr_rgb = recons_hr[:, :3]
    sr_hr_rgb = sr_hr[:, :3]
    lr_imgs_rgb = lr_imgs[:, :3] 

    true_residual_map = torch.abs(hr_imgs_rgb - recons_hr_rgb)
    true_error_map = torch.mean(true_residual_map, dim=1)

    def to_vis(x):
        return (x * 0.5 + 0.5).clamp(0, 1)

    hr_imgs_vis = to_vis(hr_imgs_rgb)
    recons_hr_vis = to_vis(recons_hr_rgb)
    sr_hr_vis = to_vis(sr_hr_rgb)

    _, _, H, W = hr_imgs_vis.shape
    lr_up = F.interpolate(lr_imgs_rgb, size=(H, W), mode="bilinear", align_corners=False)
    lr_vis = to_vis(lr_up) 

    batch_min_error = true_error_map.min()
    batch_max_error = true_error_map.max()

    if batch_max_error - batch_min_error < epsilon:
        normed_error_map = torch.zeros_like(true_error_map)
    else:
        normed_error_map = (true_error_map - batch_min_error) / (batch_max_error - batch_min_error)

    heatmap_np = cm.jet(normed_error_map.cpu().numpy())[..., :3]
    heatmap_tensor = torch.from_numpy(heatmap_np).permute(0, 3, 1, 2).to(device)

    comparison = torch.cat([
        lr_vis,
        hr_imgs_vis,
        recons_hr_vis,
        sr_hr_vis,
        heatmap_tensor
    ], dim=0)

    grid = make_grid(comparison, nrow=hr_imgs.size(0), normalize=False, padding=2)
    cbar_tensor = create_colorbar_tensor(
        vmin=batch_min_error.item(),
        vmax=batch_max_error.item()
    ).to(device)

    grid_height = grid.shape[1]
    cbar_width = 100

    cbar_resized = F.interpolate(
        cbar_tensor.unsqueeze(0),
        size=(grid_height, cbar_width),
        mode='bilinear',
        align_corners=False
    ).squeeze(0)

    padding_tensor = torch.ones(3, grid_height, 10, device=device)

    final_image_tensor = torch.cat([grid, padding_tensor, cbar_resized], dim=2)

    img_path = os.path.join(vis_dir, f'train_step_{step:07d}.png')
    torchvision.utils.save_image(final_image_tensor, img_path)

    print(f"[Visualization] Saved: {img_path}")

def main(args):
    """Main training loop."""
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    torch.autograd.set_detect_anomaly(True)
    init_distributed_mode(args)
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    assert args.global_batch_size % world_size == 0, "Batch size must be divisible by world size."
    rank = dist.get_rank() if dist.is_initialized() else 0
    device = rank % torch.cuda.device_count()
    seed = args.global_seed + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)

    if rank == 0:
        experiment_dir = f"{args.results_dir}/{args.exp_name}"
        checkpoint_dir = f"{experiment_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        wandb_logger = wandb.init(project='DSSC_MAE_Training', name=args.exp_name, config=args)
        logger.info(f"Experiment directory: {experiment_dir}")
    else:
        logger, wandb_logger = create_logger(None), None

    

    model_args_fields = {f.name for f in dataclasses.fields(ModelArgs)}
    model_kwargs = {k: v for k, v in vars(args).items() if k in model_args_fields}

    print(model_kwargs)
    model = VQ_models[args.vq_model](**model_kwargs).to(device)

    vq_loss_fields = inspect.signature(VQLoss).parameters.keys()
    loss_kwargs = {k: v for k, v in vars(args).items() if k in vq_loss_fields}
    if 'wandb_logger' in vq_loss_fields:
        loss_kwargs['wandb_logger'] = wandb_logger
    loss_fn = VQLoss(**loss_kwargs).to(device)

    def disable_all_inplace_activations_recursive(module: nn.Module):
        for m in module.modules():
            if hasattr(m, 'inplace'):
                try:
                    m.inplace = False
                except Exception:
                    pass
            if hasattr(m, '_inplace'):
                try:
                    setattr(m, '_inplace', False)
                except Exception:
                    pass

    disable_all_inplace_activations_recursive(model)
    disable_all_inplace_activations_recursive(loss_fn)

    if hasattr(loss_fn, 'perceptual') and isinstance(loss_fn.perceptual, nn.Module):
        disable_all_inplace_activations_recursive(loss_fn.perceptual)

    if dist.is_initialized():
        model = DDP(model, device_ids=[args.gpu], find_unused_parameters=True)
        loss_fn = DDP(loss_fn, device_ids=[args.gpu])


    raw_model = model.module if dist.is_initialized() else model
    ema_model = deepcopy(raw_model).to(device)
    requires_grad(ema_model, False)

    optimizer = torch.optim.Adam(model.module.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    optimizer_disc = torch.optim.Adam(loss_fn.module.discriminator.parameters(), lr=args.lr,betas=(args.beta1, args.beta2))

    sinkhorn_patch_nce_loss_fn = SinkhornPatchNCELoss(temperature=0.07, )

    ptdtype = {'none': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.mixed_precision]
    scaler_gen = torch.cuda.amp.GradScaler(enabled=(args.mixed_precision == 'fp16'))
    scaler_disc = torch.cuda.amp.GradScaler(enabled=(args.mixed_precision == 'fp16'))

    logger.info(f"Loading dataset from: {args.data_path}")
    dataset_kwargs = dnnlib.EasyDict(
        class_name=args.dataset_class_name,
        path=args.data_path,
        upscale_factor=args.upscale_factor,
        patch_size=args.image_size,
        use_labels=False,
        data_augmentation=False
    )
    dataset_obj = dnnlib.util.construct_class_by_name(**dataset_kwargs)

    dataset_sampler = DistributedSampler(
        dataset=dataset_obj,
        num_replicas=dist.get_world_size() if dist.is_initialized() else 1,
        rank=dist.get_rank() if dist.is_initialized() else 0,
        shuffle=True,  
        seed=args.global_seed
    )
    

    batch_gpu = args.global_batch_size // (dist.get_world_size() if dist.is_initialized() else 1)
    dataset_loader = torch.utils.data.DataLoader(
        dataset=dataset_obj, 
        sampler=dataset_sampler, 
        batch_size=batch_gpu,
        num_workers=args.num_workers,
        pin_memory=True
    )

    num_update_steps_per_epoch = len(dataset_loader)

    lr_scheduler_gen, _ = create_scheduler(
        optimizer=optimizer,
        sched=args.lr_scheduler,  
        num_epochs=args.epochs,
        updates_per_epoch=num_update_steps_per_epoch,
        warmup_epochs=args.lr_warmup_epochs,
        min_lr=args.lr * 0.1,
        patience_epochs=0, 
        step_on_epochs=False, 
    )

    print(f"Initialized '{args.lr_scheduler}' LR scheduler for generator: {type(lr_scheduler_gen)}")

    lr_scheduler_disc, _ =create_scheduler(
        optimizer=optimizer_disc,
        sched=args.lr_scheduler, 
        num_epochs=args.epochs,
        updates_per_epoch=num_update_steps_per_epoch,
        warmup_epochs=args.lr_warmup_epochs,
        min_lr=args.lr * 0.1,
        patience_epochs=0,  
        step_on_epochs=False,  
    )

    if lr_scheduler_disc:
        print(f"Initialized '{args.lr_scheduler}' LR scheduler for discriminator: {type(lr_scheduler_disc)}")



    dataset_iterator = iter(dataset_loader)
    logger.info(f"Dataset '{dataset_obj.name}' loaded. Num images: {len(dataset_obj):,}")

    train_steps = 0
    start_epoch = 0

    is_disc_active = args.disc_weight > 0

        
    # if args.resume_ckpt:
    #     print(f"Resuming training from checkpoint: {args.resume_ckpt}")

    #     ckpt = torch.load(args.resume_ckpt, map_location="cpu")
    #     model_state_from_ckpt = ckpt.get('model', {})


    #     print(train_steps)
    #     if model_state_from_ckpt:
    #         raw_model = model.module if dist.is_initialized() else model
    #         current_model_state = raw_model.state_dict()
    #         compatible_model_state = {
    #             k: v for k, v in model_state_from_ckpt.items() 
    #             if k in current_model_state and v.shape == current_model_state[k].shape
    #         }

    #         raw_model.load_state_dict(compatible_model_state, strict=False)
            
    #         if rank == 0:
    #             ignored_keys = [k for k in model_state_from_ckpt if k not in compatible_model_state]
    #             if ignored_keys:
    #                 print(f"Warning: Ignored mismatched/unexpected keys in 'model' state_dict: {ignored_keys[:5]}...")
    
    
    if args.resume_ckpt:
        print(f"Resuming training from checkpoint: {args.resume_ckpt}")
        ckpt = torch.load(args.resume_ckpt, map_location="cpu")
        model_state_from_ckpt = ckpt.get('model', {})

        if model_state_from_ckpt:
            raw_model = model.module if dist.is_initialized() else model
            current_model_state = raw_model.state_dict()

            loaded_keys = []
            skipped_keys = []
            shape_mismatch_keys = []
            missing_in_model_keys = []
            encoder_weights_for_sr = {}
            sr_encoder_keys_loaded = 0
            sr_encoder_keys_skipped = []

            print("Mapping 'encoder.*' weights to 'sr_encoder.*'...")
            for k_ckpt, v_ckpt in model_state_from_ckpt.items():
                if k_ckpt.startswith("encoder."):
                    k_sr = k_ckpt.replace("encoder.", "sr_encoder.", 1)
                    
                    if k_sr in current_model_state:
                        if v_ckpt.shape == current_model_state[k_sr].shape:
                            encoder_weights_for_sr[k_ckpt.replace("encoder.", "", 1)] = v_ckpt  # 注意这里：存储为局部键名
                            loaded_keys.append(f"{k_ckpt} -> {k_sr}")
                            sr_encoder_keys_loaded += 1
                        else:
                            shape_mismatch_keys.append(f"{k_ckpt} -> {k_sr} (Shape: ckpt {v_ckpt.shape}, model {current_model_state[k_sr].shape})")
                            sr_encoder_keys_skipped.append(f"{k_ckpt} -> {k_sr}")
                    else:
                        missing_in_model_keys.append(f"{k_ckpt} -> {k_sr} (sr_encoder key not found in model)")
                        sr_encoder_keys_skipped.append(f"{k_ckpt} -> {k_sr}")

            if encoder_weights_for_sr:
                load_info_sr = raw_model.sr_encoder.load_state_dict(encoder_weights_for_sr, strict=False)
                if rank == 0:
                    print(f"Loaded {sr_encoder_keys_loaded} weights into SR encoder.")
                    if load_info_sr.missing_keys:
                        print(f"  - SR Encoder Missing keys: {load_info_sr.missing_keys[:10]}...")
                    if load_info_sr.unexpected_keys:
                        print(f"  - SR Encoder Unexpected keys: {load_info_sr.unexpected_keys[:10]}...")


            encoder_weights_for_hr = {}
            hr_encoder_keys_loaded = 0
            
            print("Loading 'encoder.*' weights to HR encoder (model.encoder)...")
            for k_ckpt, v_ckpt in model_state_from_ckpt.items():
                if k_ckpt.startswith("encoder."):
                    k_hr_local = k_ckpt.replace("encoder.", "", 1) 
                    
                    if k_ckpt in current_model_state:  
                        if v_ckpt.shape == current_model_state[k_ckpt].shape:
                            encoder_weights_for_hr[k_hr_local] = v_ckpt
                            loaded_keys.append(f"{k_ckpt} -> {k_ckpt}")  
                            hr_encoder_keys_loaded += 1
                        else:
                            shape_mismatch_keys.append(f"{k_ckpt} -> {k_ckpt} (Shape: ckpt {v_ckpt.shape}, model {current_model_state[k_ckpt].shape})")
                    else:
                        missing_in_model_keys.append(f"{k_ckpt} -> {k_ckpt} (encoder key not found in model)")
            
            if encoder_weights_for_hr:
                load_info_hr = raw_model.encoder.load_state_dict(encoder_weights_for_hr, strict=False)
                if rank == 0:
                    print(f"Loaded {hr_encoder_keys_loaded} weights into HR encoder (model.encoder).")
                    if load_info_hr.missing_keys:
                        print(f"  - HR Encoder Missing keys: {load_info_hr.missing_keys[:10]}...")
                    if load_info_hr.unexpected_keys:
                        print(f"  - HR Encoder Unexpected keys: {load_info_hr.unexpected_keys[:10]}...")

            print("Loading remaining compatible parameters into the entire model...")
            remaining_state_to_load = {}
            
            for k_ckpt, v_ckpt in model_state_from_ckpt.items():
                if k_ckpt.startswith("encoder."):
                    continue

                if k_ckpt in current_model_state:
                    if v_ckpt.shape == current_model_state[k_ckpt].shape:
                        remaining_state_to_load[k_ckpt] = v_ckpt
                        loaded_keys.append(k_ckpt)
                    else:
                        shape_mismatch_keys.append(f"{k_ckpt} (Shape: ckpt {v_ckpt.shape}, model {current_model_state[k_ckpt].shape})")
                else:
                    missing_in_model_keys.append(f"{k_ckpt} (not found in model)")

            load_info_main = raw_model.load_state_dict(remaining_state_to_load, strict=False)

            if rank == 0:
                print(f"Main model loading completed.")
                print(f"  - Main Loading - Missing keys: {load_info_main.missing_keys}")
                print(f"  - Main Loading - Unexpected keys: {load_info_main.unexpected_keys}")

            if rank == 0:
                print("\n" + "="*80)
                print("PARAMETER LOADING SUMMARY:")
                print("="*80)
                
                print(f"\n✅ SUCCESSFULLY LOADED PARAMETERS ({len(loaded_keys)}):")
                for key in loaded_keys[:50]:
                    print(f"  - {key}")
                if len(loaded_keys) > 50:
                    print(f"  ... and {len(loaded_keys) - 50} more")
                
                if shape_mismatch_keys:
                    print(f"\n❌ SHAPE MISMATCH ({len(shape_mismatch_keys)}):")
                    for key_info in shape_mismatch_keys[:50]:
                        print(f"  - {key_info}")
                    if len(shape_mismatch_keys) > 50:
                        print(f"  ... and {len(shape_mismatch_keys) - 50} more")
                
                if missing_in_model_keys:
                    print(f"\n CHECKPOINT KEY NOT IN MODEL ({len(missing_in_model_keys)}):")
                    for key_info in missing_in_model_keys[:50]:
                        print(f"  - {key_info}")
                    if len(missing_in_model_keys) > 50:
                        print(f"  ... and {len(missing_in_model_keys) - 50} more")
                all_model_keys = set(current_model_state.keys())
                all_checkpoint_keys = set(model_state_from_ckpt.keys())
                checkpoint_keys_with_mapping = set()
                for k in all_checkpoint_keys:
                    if k.startswith("encoder."):
                        checkpoint_keys_with_mapping.add(k.replace("encoder.", "sr_encoder.", 1))
                        checkpoint_keys_with_mapping.add(k)
                    else:
                        checkpoint_keys_with_mapping.add(k)
                
                missing_from_checkpoint = all_model_keys - checkpoint_keys_with_mapping
                if missing_from_checkpoint:
                    print(f"\n🔵 PARAMETERS IN MODEL BUT NOT IN CHECKPOINT ({len(missing_from_checkpoint)}):")
                    for key in sorted(list(missing_from_checkpoint))[:50]:
                        print(f"  - {key}")
                    if len(missing_from_checkpoint) > 50:
                        print(f"  ... and {len(missing_from_checkpoint) - 50} more")
                
                print("="*80)

        if 'discriminator' in ckpt and is_disc_active:
            disc_state_from_ckpt = ckpt['discriminator']
            raw_loss_fn = loss_fn.module if dist.is_initialized() else loss_fn
            current_disc_state = raw_loss_fn.discriminator.state_dict()

            compatible_disc_state = {}
            disc_loaded_keys = []
            disc_skipped_keys = []

            for k, v in disc_state_from_ckpt.items():
                if k in current_disc_state and v.shape == current_disc_state[k].shape:
                    compatible_disc_state[k] = v
                    disc_loaded_keys.append(k)
                else:
                    disc_skipped_keys.append(f"{k} (shape: {v.shape if hasattr(v, 'shape') else 'N/A'})")

            raw_loss_fn.discriminator.load_state_dict(compatible_disc_state, strict=False)
            
            if rank == 0:
                print(f"\nDiscriminator loading summary:")
                print(f"  - Loaded: {len(disc_loaded_keys)} keys")
                print(f"  - Skipped: {len(disc_skipped_keys)} keys")
                if disc_loaded_keys:
                    print(f"  - Loaded keys (first 10): {disc_loaded_keys[:10]}")
                if disc_skipped_keys:
                    print(f"  - Skipped keys (first 10): {disc_skipped_keys[:10]}")

        if 'ema' in ckpt:
            try:
                ema_model.load_state_dict(ckpt['ema'])
                if rank == 0:
                    print("EMA weights loaded successfully.")
            except RuntimeError as e:
                if rank == 0:
                    print(f"Could not load EMA state_dict due to mismatch, skipping. Error: {e}")
        else:
            if rank == 0:
                print("No EMA in checkpoint. EMA will be initialized from current model.")
        if rank == 0:
            print("Warning: Skipping optimizer state loading due to potential architecture changes.")


    dataset_sampler.set_epoch(start_epoch)
    dataset_iterator = iter(dataset_loader)
    val_dataset_kwargs = dnnlib.EasyDict(
        class_name=args.dataset_class_name,
        path=args.data_path_val,  # 假设验证集路径命名一致
        upscale_factor=args.upscale_factor,
        patch_size=args.image_size,
        use_labels=False,
        data_augmentation=False  # 验证集一般不做数据增强
    )
    val_dataset_obj = dnnlib.util.construct_class_by_name(**val_dataset_kwargs)
    val_loader = torch.utils.data.DataLoader(
        val_dataset_obj,
        batch_size=batch_gpu,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    logger.info(f"Validation dataset '{val_dataset_obj.name}' loaded. Num images: {len(val_dataset_obj):,}")

    logger.info(f"Training for {args.max_train_steps} steps...")
    progress_bar = tqdm(range(train_steps, args.max_train_steps), 
                    initial=train_steps, 
                    total=args.max_train_steps, 
                    disable=(dist.is_initialized() and dist.get_rank() != 0))
    
    epoch=start_epoch
    freeze_decoder_components(model)
    if dist.get_rank() == 0: 
        print("\n--- Verifying Trainable Parameters ---")
        trainable_gen_params_count = 0
        total_gen_params_count = 0
        trainable_gen_parameter_names = []

        print("Checking Generator (model):")
        for name, param in model.named_parameters():
            total_gen_params_count += param.numel()
            if param.requires_grad:
                trainable_gen_params_count += param.numel()
                trainable_gen_parameter_names.append(name)
                print(f"  - Trainable: {name}")

        print(f"Total parameters in Generator: {total_gen_params_count:,}")
        print(f"Number of trainable parameters in Generator: {trainable_gen_params_count:,}")
        if trainable_gen_params_count > 0:
             print("Trainable Generator parameter names (first ~10):")
             for name in trainable_gen_parameter_names[:10]:
                 print(f"  - {name}")
             if len(trainable_gen_parameter_names) > 10:
                 print(f"  ... and {len(trainable_gen_parameter_names) - 10} more.")
        else:
             print("Warning: No trainable parameters found in Generator!")

            
    

    for step in progress_bar:

        try:
            batch = next(dataset_iterator)
        except StopIteration:
            epoch += 1
            print(f"\n--- DataLoader exhausted. Starting new epoch: {epoch} ---")
            dataset_sampler.set_epoch(epoch)
            dataset_iterator = iter(dataset_loader)
            batch = next(dataset_iterator)
        hr_imgs_raw,lr_imgs_raw = batch
        hr_imgs_raw = hr_imgs_raw.to(device, non_blocking=True)
        lr_imgs_raw = lr_imgs_raw.to(device, non_blocking=True)
        optimizer.zero_grad()
        
        with torch.cuda.amp.autocast(dtype=ptdtype, enabled=(args.mixed_precision != 'none')):
            hr_imgs = hr_imgs_raw.to(dtype=ptdtype) 
            lr_imgs = lr_imgs_raw.to(dtype=ptdtype) 
            recons_hr, diff, info, sr_hr, latent_sequence_hr, latent_sequence_lr, hr_tokens, sr_tokens= model(hr_imgs,lr_imgs)
            
            loss_sr_gan = loss_fn(diff,  hr_imgs, sr_hr, optimizer_idx=0, global_step=step, lr_image=lr_imgs) * args.sr_loss_weight
            
            loss_tokens_l1 = F.l1_loss(sr_tokens, hr_tokens) * args.tokens_l1_weight

            loss_align = sinkhorn_patch_nce_loss_fn(
                    z_hr=latent_sequence_hr,
                    z_lr=latent_sequence_lr,
                ) * args.align_loss_weight # 使用全局平均特征进行对比
            
            total_gen_loss = loss_sr_gan + loss_tokens_l1 + loss_align #+ loss_recon_gan# + loss_latent_l1 #+ loss_align + loss_recon_gan

        scaler_gen.scale(total_gen_loss).backward()


        scaler_gen.step(optimizer)
        scaler_gen.update()
        update_ema(ema_model, model.module)

        if lr_scheduler_gen is not None:
            lr_scheduler_gen.step_update(step + 1)
            
        if rank == 0:
            progress_bar.set_postfix(
                gen_loss=total_gen_loss.item(), 
                loss_align=loss_align.item(), 
                loss_tokens_l1=loss_tokens_l1.item(), 
                lr=optimizer.param_groups[0]['lr']
            )

        if rank == 0 and (step + 1) % args.vis_every2 == 0: 
            raw_model = model.module if dist.is_initialized() else model
            raw_model.eval()
            with torch.no_grad(): 
                with torch.cuda.amp.autocast(dtype=ptdtype, enabled=(args.mixed_precision != 'none')):
                    hr_imgs_vis = hr_imgs_raw[:8].to(dtype=ptdtype)
                    lr_imgs_vis = lr_imgs_raw[:8].to(dtype=ptdtype)
                    recons_hr_eval, _, _, sr_hr_eval, _, _, _, _ = raw_model(hr_imgs_vis,lr_imgs_vis)
            
            raw_model.train()

            save_training_visualization(
                raw_model,
                hr_imgs_vis,     
                recons_hr_eval,    
                sr_hr_eval,
                lr_imgs_vis,
                step + 1,
                f"{args.results_dir}/{args.exp_name}",
                device
            )
            
            metrics = evaluate_batch(
                recons_hr_eval, 
                hr_imgs_vis, 
                device
            )
            print(f"Step {step+1}: Batch PSNR={metrics['psnr']:.2f}, SSIM={metrics['ssim']:.4f}, LPIPS={metrics['lpips']:.4f}")

            if wandb_logger is not None:
                wandb_logger.log({"Validation/Batch_PSNR": metrics['psnr']}, step=step)

        if rank == 0 and (step + 1) % args.log_every == 0:
            log_data = {
                "step": step + 1,
                "loss/total_gen": total_gen_loss.item(),
                "loss/sr_gan": loss_sr_gan.item(),
                "loss/tokens_l1": loss_tokens_l1.item(),
                "loss/align": loss_align.item(),
                "lr": optimizer.param_groups[0]['lr']
            }
            wandb_logger.log(log_data)
            logger.info(f"Step {step+1}/{args.max_train_steps}: {log_data}")

        if rank == 0 and (step + 1) % args.val_every == 0:
            print(f"\n[Validation] Running evaluation at step {step+1} ...")
            raw_model = model.module if dist.is_initialized() else model
            run_validation(raw_model, val_loader, device, ptdtype, args, logger)


        if rank == 0 and (step + 1) % args.ckpt_every == 0:
            checkpoint = {
                "model": model.module.state_dict(),
                "ema": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "optimizer_disc": optimizer_disc.state_dict(),
                "steps": step + 1,
                "args": args
            }
            ckpt_path = f"{checkpoint_dir}/{step+1:07d}.pt"
            torch.save(checkpoint, ckpt_path)
            logger.info(f"Saved checkpoint to {ckpt_path}")
            manage_checkpoints(checkpoint_dir, keep_last_n=5)

    logger.info("Training finished!")
    dist.destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="yaml")
    parser.add_argument("--results-dir", type=str, default="results_phase1b", help="result path")
    parser.add_argument("--exp-name", type=str, default="dsscmae-phase1b-vitbase128", help="ex-name")
    parser.add_argument("--data-path", type=str, default="/mnt/data10/maoyujie/SR/pickled_datasets_aligned/train_90000.pkl", help="train dataset path (pickle)")
    parser.add_argument("--data-path-val", type=str, default="/mnt/data10/maoyujie/SR/pickled_datasets_aligned/val_10000.pkl", help="val dataset path (pickle)")
    parser.add_argument("--dataset-class-name", type=str, default="training.dataset.PickleRSSRDataset", help="dataset path")
    parser.add_argument("--upscale-factor", type=int, default=8, help="upscale factor for SR")
    parser.add_argument("--patch-size", type=int, default=128, help="patch_size") 
    parser.add_argument("--max-train-steps", type=int, default=150000, help="train steps") 

    parser.add_argument("--resume-ckpt", type=str, 
        default="phase1satge1.pt", help="Path to the checkpoint file to resume training from.")

    parser.add_argument("--align-loss-weight", type=float, default=0.05)
    parser.add_argument("--latent-l1-weight", type=float, default=0.000)
    parser.add_argument("--tokens-l1-weight", type=float, default=1.0)
    parser.add_argument("--aux-loss-weight", type=float, default=5.0)
    parser.add_argument("--sr-loss-weight", type=float, default=1.0)
    parser.add_argument("--dino-loss-weight", type=float, default=1.0)


    parser.add_argument("--exp-index", type=str, default=None, help="experiment index") 
    parser.add_argument("--cloud-save-path", type=str, help='please specify a cloud disk path, if not, local path')
    parser.add_argument("--no-local-save", type=str2bool, default=False, help='no save checkpoints to local path for limited disk volume')
    parser.add_argument("--vq-model", type=str, choices=list(VQ_models.keys()), default="SRDSSCMaskAE-16")
    parser.add_argument("--vq-ckpt", type=str, default=None, help="ckpt path for resume training")
    parser.add_argument("--finetune", type=str2bool, default=False, help="finetune a pre-trained vq model")
    parser.add_argument("--ema", type=str2bool, default=True, help="whether using ema training")
    parser.add_argument("--codebook-size", type=int, default=16386, help="codebook size for vector quantization")
    parser.add_argument("--codebook-embed-dim", type=int, default=128, help="codebook dimension for vector quantization")
    parser.add_argument("--codebook-l2-norm", type=str2bool, default=True, help="l2 norm codebook")
    parser.add_argument("--codebook-weight", type=float, default=1.0, help="codebook loss weight for vector quantization")
    parser.add_argument("--entropy-loss-ratio", type=float, default=0.0, help="entropy loss ratio in codebook loss")
    parser.add_argument("--vq-loss-ratio", type=float, default=1.0, help="vq loss ratio in codebook loss")
    parser.add_argument("--commit-loss-beta", type=float, default=0.25, help="commit loss beta in codebook loss")
    parser.add_argument("--reconstruction-weight", type=float, default=1.0, help="reconstruction loss weight of image pixel")
    parser.add_argument("--reconstruction-loss", type=str, default='l1', choices=['l1', 'l2'])
    parser.add_argument("--kl-loss-weight", type=float, default=0.000001)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--num-codebooks", type=int, default=1)
    
    parser.add_argument("--perceptual-weight", type=float, default=0.0, help="perceptual loss weight of LPIPS")
    parser.add_argument("--perceptual-loss", type=str, default='vgg', help="perceptual loss type of LPIPS", choices=['vgg', 'timm', 'tv'])
    parser.add_argument("--perceptual-model", type=str, default='vgg', help="perceptual loss model of LPIPS")
    parser.add_argument("--perceptual-dino-variants", type=str, default='depth12_no_train', help="perceptual loss model of LPIPS")
    parser.add_argument("--perceptual-intermediate-loss", type=str2bool, default=False, help="perceptual loss compute at intermedia features of LPIPS")
    parser.add_argument("--perceptual-logit-loss", type=str2bool, default=False, help="perceptual loss compute at logits of LPIPS")
    parser.add_argument("--perceptual-resize", type=str2bool, default=False, help="perceptual loss compute at resized images of LPIPS")
    parser.add_argument("--perceptual-warmup", type=int, default=None, help="iteration to warmup perceptual loss")
    
    parser.add_argument("--disc-weight", type=float, default=0.0000, help="discriminator loss weight for gan training")
    parser.add_argument("--disc-start", type=int, default=0, help="iteration to start discriminator training and loss")
    parser.add_argument("--disc-dim", type=int, default=64, help="discriminator channel base dimension")
    parser.add_argument("--disc-type", type=str, choices=['patchgan', 'stylegan', 'maskbit', 'dino','dual'], default='maskbit', help="discriminator type")
    parser.add_argument("--disc-loss", type=str, choices=['hinge', 'vanilla', 'non-saturating'], default='hinge', help="discriminator loss")
    parser.add_argument("--gen-loss", type=str, choices=['hinge', 'non-saturating'], default='hinge', help="generator loss for gan training")
    parser.add_argument("--lecam-loss-weight", type=float, default=None)
    parser.add_argument("--use-diff-aug",type=str2bool, default=False)
    parser.add_argument("--disc-cr-loss-weight", type=float, default=0.0, help="discriminator consistency loss weight for gan training")
    parser.add_argument("--disc-adaptive-weight",type=str2bool, default=False)
    
    parser.add_argument("--compile", type=str2bool, default=False)
    parser.add_argument("--dropout-p", type=float, default=0.0, help="dropout_p")
    parser.add_argument("--dataset", type=str, default='imagenet')
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--optimizer", type=str, default='adamw')
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_warmup_epochs", type=int, default=1)
    parser.add_argument("--lr-scheduler", type=str, default='cosine')
    parser.add_argument("--lr-warmup-steps", type=int, default=1000)
    parser.add_argument("--lr-min", type=float, default=5e-5)

    parser.add_argument("--weight-decay", type=float, default=0.005, help="Weight decay to use.")
    parser.add_argument("--beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--beta2", type=float, default=0.995, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--max-grad-norm", default=1.0, type=float, help="Max gradient norm.")
    
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--vis-every", type=int, default=500)
    parser.add_argument("--vis-every2", type=int, default=500)
    parser.add_argument('--val-every', type=int, default=1000, help="Run validation every N steps")

    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--mixed-precision", type=str, default='bf16', choices=["none", "fp16", "bf16"]) 

    parser.add_argument("--enc-type", type=str, default="vit")
    parser.add_argument("--dec-type", type=str, default="vit")
    parser.add_argument("--sr_dec-type", type=str, default="vit")
    parser.add_argument("--num-latent-tokens", type=int, default=256)
    parser.add_argument("--encoder-model", type=str, default='vit_base_patch16_224', help='encoder model name')
    parser.add_argument("--decoder-model", type=str, default='vit_base_patch16_224', help='decoder model name')
    parser.add_argument("--sr-encoder-model", type=str, default='vit_base_patch16_224', help='decoder model name')
    parser.add_argument("--enc-tuning-method", type=str, default='frozen', help='tuning method for encoder', choices=['full', 'lora', 'frozen'])
    parser.add_argument("--sr-enc-tuning-method", type=str, default='full', help='tuning method for encoder', choices=['full', 'lora', 'frozen'])
    parser.add_argument("--dec-tuning-method", type=str, default='frozen', help='tuning method for decoder', choices=['full', 'lora', 'frozen'])
    parser.add_argument("--encoder-pretrained", type=str2bool, default=True, help='load pre-trained weight for encoder')
    parser.add_argument("--decoder-pretrained", type=str2bool, default=False, help='load pre-trained weight for decoder')
    parser.add_argument("--encoder-patch-size", type=int, default=16, help='encoder patch size')
    parser.add_argument("--decoder-patch-size", type=int, default=16, help='decoder patch size')
    parser.add_argument("--to-pixel", type=str, default="linear_conv")
    
    parser.add_argument("--repa", type=str2bool, default=False, help='use repa')
    parser.add_argument('--repa-model', type=str, default='vit_tiny_patch16_224', help='repa model name')
    parser.add_argument('--repa-patch-size', type=int, default=16, help='repa patch size')
    parser.add_argument('--repa-proj-dim', type=int, default=1024, help='repa embed dim')
    parser.add_argument('--repa-loss-weight', type=float, default=0.1, help='repa loss weight')
    parser.add_argument('--repa-align', type=str, default='global', help='align repa feature', choices=['global', 'avg_1d', 'avg_2d', 'avg_1d_shuffle'])

    parser.add_argument("--aux-decoder-model", type=str, default='vit_tiny_patch14_dinov2_movq', help='aux decoder model name')
    parser.add_argument("--aux-loss-mask", type=str2bool, default='False', help='compute loss only at mask region')
    parser.add_argument("--aux-hog-dec", type=str2bool, default=False, help='aux decoder hog decoder')
    parser.add_argument("--aux-dino-dec", type=str2bool, default=False, help='aux decoder dino decoder')
    parser.add_argument("--aux-clip-dec", type=str2bool, default=False, help='aux decoder hog decoder')
    parser.add_argument("--aux-supcls-dec", type=str2bool, default=False, help='aux decoder hog decoder')
    

    parser.add_argument("--enc-token-drop", type=float, default=0.0, help='encoder token drop')
    parser.add_argument("--enc-token-drop-max", type=float, default=0.0, help='maximum drop rate')
    
  
    args = parser.parse_args()
    if args.config is not None:
        with open(args.config, 'r', encoding='utf-8') as f:
            file_yaml = yaml.YAML()
            config_args = file_yaml.load(f)
            parser.set_defaults(**config_args)
    
    args = parser.parse_args()
    safe_main(main, args)