"""
This script implements Stage 1a, which is dedicated to training the Vision Transformer (ViT) backbone for Phase 1 Stage 1 utilizing High-Resolution (HR) data.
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
        print(f"\n\n{'='*60}\n Exception on Rank {rank}:\n{traceback.format_exc()}\n{'='*60}\n\n", file=sys.stderr)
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
from training.losses.vq_loss_1 import VQLoss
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

def disable_all_inplace_activations(module: nn.Module):
    for m in module.modules():
        if hasattr(m, 'inplace'):
            m.inplace = False

import torchvision
from torchvision.utils import make_grid
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_sk
from lpips import LPIPS
from torchmetrics import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

@torch.no_grad()
def evaluate_batch(recon_images, hr_images, device):
    hr_mean = torch.tensor([0.16890605, 0.18224457, 0.19438939, 0.4016932], dtype=torch.float32, device=device).view(1, 4, 1, 1)
    hr_std = torch.tensor([0.06145969, 0.0790754, 0.10066137, 0.20581774], dtype=torch.float32, device=device).view(1, 4, 1, 1)  #Statistics calculated from the dataset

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
def run_validation(model, val_loader, device, ptdtype, args, logger, wandb_logger):
    model.eval()

    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    from lpips import LPIPS

    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_metric = LPIPS(net='alex').to(device)

    hr_mean = torch.tensor([0.16890605, 0.18224457, 0.19438939, 0.4016932],
                           dtype=torch.float32, device=device).view(1, 4, 1, 1)
    hr_std = torch.tensor([0.06145969, 0.0790754, 0.10066137, 0.20581774],
                          dtype=torch.float32, device=device).view(1, 4, 1, 1)    #Statistics calculated from the dataset

    psnr_scores, ssim_scores, lpips_scores = [], [], []

    from tqdm import tqdm
    for batch in tqdm(val_loader, desc="Validating", leave=False):
        hr_imgs, lr_imgs = batch
        hr_imgs = hr_imgs.to(device, non_blocking=True, dtype=ptdtype)
        lr_imgs = lr_imgs.to(device, non_blocking=True, dtype=ptdtype)

        with torch.cuda.amp.autocast(dtype=ptdtype, enabled=(args.mixed_precision != 'none')):
            recons_hr, _, _ = model(hr_imgs)

        recon_images_01 = (recons_hr * hr_std + hr_mean).clamp(0, 1)
        hr_images_01 = (hr_imgs * hr_std + hr_mean).clamp(0, 1)
        batch_psnr = psnr_metric(recon_images_01, hr_images_01)
        batch_ssim = ssim_metric(recon_images_01, hr_images_01)
        recon_lpips_input = (recon_images_01[:, :3, :, :] * 2.0 - 1.0).clamp(-1, 1)
        hr_lpips_input = (hr_images_01[:, :3, :, :] * 2.0 - 1.0).clamp(-1, 1)
        recon_rgb = recon_lpips_input[:, [2, 1, 0], :, :]
        hr_rgb = hr_lpips_input[:, [2, 1, 0], :, :]
        batch_lpips = lpips_metric(recon_rgb, hr_rgb)

        psnr_scores.append(batch_psnr.item())
        ssim_scores.append(batch_ssim.item())
        lpips_scores.append(batch_lpips.mean().item())

    avg_psnr = sum(psnr_scores) / len(psnr_scores)
    avg_ssim = sum(ssim_scores) / len(ssim_scores)
    avg_lpips = sum(lpips_scores) / len(lpips_scores)

    model.train()

    logger.info(f"[Validation] PSNR={avg_psnr:.2f}, SSIM={avg_ssim:.4f}, LPIPS={avg_lpips:.4f}")
    if wandb_logger:
        wandb_logger.log({
            "Validation/PSNR": avg_psnr,
            "Validation/SSIM": avg_ssim,
            "Validation/LPIPS": avg_lpips
        })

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
def save_training_visualization(model, hr_imgs, recons_hr, step, results_dir, device, epsilon=1e-6):
    vis_dir = os.path.join(results_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    hr_imgs = hr_imgs.float().detach()
    recons_hr = recons_hr.float().detach()

    hr_imgs_rgb = hr_imgs[:, :3, :, :]
    recons_hr_rgb = recons_hr[:, :3, :, :]
    
    true_residual_map = torch.abs(hr_imgs_rgb - recons_hr_rgb)
    true_error_map = torch.mean(true_residual_map, dim=1) 
    
    hr_imgs_vis = (hr_imgs_rgb * 0.5 + 0.5).clamp(0, 1)
    recons_hr_vis = (recons_hr_rgb * 0.5 + 0.5).clamp(0, 1)
    
    batch_min_error = true_error_map.min()
    batch_max_error = true_error_map.max()
    
    if batch_max_error - batch_min_error < epsilon:
        normed_error_map = torch.zeros_like(true_error_map)
    else:
        normed_error_map = (true_error_map - batch_min_error) / (batch_max_error - batch_min_error)
        
    normed_error_map_np = normed_error_map.cpu().numpy()
    heatmap_rgba_np = cm.jet(normed_error_map_np) 
    heatmap_rgb_np = heatmap_rgba_np[..., :3]
    heatmap_batch_tensor = torch.from_numpy(heatmap_rgb_np).permute(0, 3, 1, 2).to(device)

    comparison = torch.cat([hr_imgs_vis, recons_hr_vis, heatmap_batch_tensor], dim=0)
    grid = make_grid(comparison, nrow=hr_imgs.size(0), normalize=False, padding=2)
    
    cbar_tensor = create_colorbar_tensor(
        vmin=batch_min_error.item(), 
        vmax=batch_max_error.item()
    ).to(device)
    
    grid_height = grid.shape[1]
    cbar_width = 100 
    cbar_tensor_resized = F.interpolate(cbar_tensor.unsqueeze(0), size=(grid_height, cbar_width), mode='bilinear', align_corners=False).squeeze(0)
    padding_tensor = torch.ones(3, grid_height, 10, device=device)
    final_image_tensor = torch.cat([grid, padding_tensor, cbar_tensor_resized], dim=2)

    img_path = os.path.join(vis_dir, f'train_step_{step:07d}.png')
    torchvision.utils.save_image(final_image_tensor, img_path)
    print(f"Saved visualization to: {img_path}")

def get_current_mask_ratio(step, args):
        start_ratio = args.enc_token_drop 
        start_step = args.mask_decay_start_step 
        end_step = args.mask_decay_end_step  

        if step < start_step:
            return start_ratio
        elif step >= start_step and step < end_step:
            progress = (step - start_step) / (end_step - start_step) 
            current_ratio = start_ratio + (0.0 - start_ratio) * progress
            return current_ratio
        else:
            return 0.0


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
    optimizer = torch.optim.AdamW(model.module.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer_disc = torch.optim.AdamW(loss_fn.module.discriminator.parameters(), lr=args.lr)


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
        data_augmentation=True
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

        
    if args.resume_ckpt:
        print(f"Resuming training from checkpoint: {args.resume_ckpt}")
        ckpt = torch.load(args.resume_ckpt, map_location="cpu")

        model_state_from_ckpt = ckpt.get('model', {})

        train_steps = ckpt.get('steps', 0)
        start_epoch = train_steps // len(dataset_loader)

        print(train_steps)
        if model_state_from_ckpt:
            raw_model = model.module if dist.is_initialized() else model
            current_model_state = raw_model.state_dict()
            
            compatible_model_state = {
                k: v for k, v in model_state_from_ckpt.items() 
                if k in current_model_state and v.shape == current_model_state[k].shape
            }

            raw_model.load_state_dict(compatible_model_state, strict=False)
            
            if rank == 0:
                ignored_keys = [k for k in model_state_from_ckpt if k not in compatible_model_state]
                if ignored_keys:
                    print(f"Warning: Ignored mismatched/unexpected keys in 'model' state_dict: {ignored_keys[:5]}...")

        if 'discriminator' in ckpt and is_disc_active:
            disc_state_from_ckpt = ckpt['discriminator']
            raw_loss_fn = loss_fn.module if dist.is_initialized() else loss_fn
            current_disc_state = raw_loss_fn.discriminator.state_dict()

            compatible_disc_state = {
                k: v for k, v in disc_state_from_ckpt.items()
                if k in current_disc_state and v.shape == current_disc_state[k].shape
            }
            
            raw_loss_fn.discriminator.load_state_dict(compatible_disc_state, strict=False)
            
            if rank == 0:
                ignored_keys = [k for k in disc_state_from_ckpt if k not in compatible_disc_state]
                if ignored_keys:
                    print(f"Warning: Ignored mismatched/unexpected keys in 'discriminator' state_dict: {ignored_keys[:5]}...")

        if 'ema' in ckpt:
            try:
                ema_model.load_state_dict(ckpt['ema'])
            except RuntimeError as e:
                if rank == 0:
                    print(f"Could not load EMA state_dict due to mismatch, skipping. Error: {e}")

        if rank == 0:
            print("Warning: Skipping optimizer state loading due to potential architecture changes.")

    dataset_sampler.set_epoch(start_epoch)
    dataset_iterator = iter(dataset_loader)

    val_dataset_kwargs = dnnlib.EasyDict(
        class_name=args.dataset_class_name,
        path=args.data_path_val,  
        upscale_factor=args.upscale_factor,
        patch_size=args.image_size,
        use_labels=False,
        data_augmentation=False  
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

        current_mask_ratio = args.enc_token_drop
        
        with torch.cuda.amp.autocast(dtype=ptdtype, enabled=(args.mixed_precision != 'none')):

            hr_imgs = hr_imgs_raw.to(dtype=ptdtype) 
            lr_imgs = lr_imgs_raw.to(dtype=ptdtype) 
            upsampled_lr_imgs = F.interpolate(lr_imgs, size=hr_imgs.shape[-2:], mode='bicubic', align_corners=False)
            if step>=args.mask_decay_start_step:
                current_mask_ratio = get_current_mask_ratio(step, args)
                recons_hr, diff, info = model(hr_imgs, mask_ratio_override=current_mask_ratio)
            else:
                recons_hr, diff, info = model(hr_imgs)
            
            loss_recon_gan = loss_fn(diff, hr_imgs, recons_hr, optimizer_idx=0, global_step=step, lr_image=upsampled_lr_imgs)
            dino_rec_loss, hog_rec_loss, clip_rec_loss = diff[-3:]
            loss_aux = ( hog_rec_loss + clip_rec_loss) * args.aux_loss_weight

            total_gen_loss = loss_recon_gan + loss_aux

        scaler_gen.scale(total_gen_loss).backward()


        scaler_gen.step(optimizer)
        scaler_gen.update()
        update_ema(ema_model, model.module)

        optimizer_disc.zero_grad()
        
        with torch.cuda.amp.autocast(dtype=ptdtype):
            loss_disc = loss_fn(torch.tensor(0.0), hr_imgs, recons_hr.detach(), optimizer_idx=1, global_step=step, lr_image=upsampled_lr_imgs)
        
        scaler_disc.scale(loss_disc).backward()
        scaler_disc.step(optimizer_disc)
        scaler_disc.update()
        if lr_scheduler_gen is not None:
            lr_scheduler_gen.step_update(step + 1)
        if lr_scheduler_disc is not None:
            lr_scheduler_disc.step_update(step + 1)

            
        if rank == 0:
            progress_bar.set_postfix(
                gen_loss=total_gen_loss.item(), 
                aux_loss=loss_aux.item(), 
                lr=optimizer.param_groups[0]['lr'],
                mask_ratio=current_mask_ratio
            )


        if rank == 0 and (step + 1) % args.vis_every2 == 0:  
            raw_model = model.module if dist.is_initialized() else model
            raw_model.eval()
            with torch.no_grad(): 
                with torch.cuda.amp.autocast(dtype=ptdtype, enabled=(args.mixed_precision != 'none')):
                    hr_imgs_vis = hr_imgs_raw[:8].to(dtype=ptdtype)
                    recons_hr_eval, _, _ = raw_model(hr_imgs_vis)
            
            raw_model.train()
            save_training_visualization(
                raw_model,
                hr_imgs_vis,      
                recons_hr_eval,   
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
                "loss/recon_gan": loss_recon_gan.item(),
                "loss/aux": loss_aux.item() if isinstance(loss_aux, torch.Tensor) else loss_aux,
                "loss/disc": loss_disc.item(),
                "lr": optimizer.param_groups[0]['lr']
            }
            wandb_logger.log(log_data)
            logger.info(f"Step {step+1}/{args.max_train_steps}: {log_data}")

        if rank == 0 and (step + 1) % args.val_every == 0:
            print(f"\n[Validation] Running evaluation at step {step+1} ...")
            raw_model = model.module if dist.is_initialized() else model
            run_validation(raw_model, val_loader, device, ptdtype, args, logger, wandb_logger)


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
    parser.add_argument("--results-dir", type=str, default="results_phase1a", help="result path")
    parser.add_argument("--exp-name", type=str, default="dsscmae-phase1a-vitbase128", help="ex-name")
    parser.add_argument("--data-path", type=str, default="/mnt/data10/maoyujie/SR/pickled_datasets_aligned/train_90000.pkl", help="train dataset path (pickle)")
    parser.add_argument("--data-path-val", type=str, default="/mnt/data10/maoyujie/SR/pickled_datasets_aligned/val_10000.pkl", help="val dataset path (pickle)")
    parser.add_argument("--dataset-class-name", type=str, default="training.dataset.PickleRSSRDataset", help="dataset path")
    parser.add_argument("--upscale-factor", type=int, default=8, help="upscale factor for SR")
    parser.add_argument("--patch-size", type=int, default=128, help="patch_size") 
    parser.add_argument("--max-train-steps", type=int, default=250000, help="train steps") 
    parser.add_argument("--resume-ckpt", type=str, default=None, help="Path to the checkpoint file to resume training from.")
    parser.add_argument("--aux-loss-weight", type=float, default=1.0, help="aux-loss-weight")


    parser.add_argument("--exp-index", type=str, default=None, help="experiment index")
    parser.add_argument("--cloud-save-path", type=str, help='please specify a cloud disk path, if not, local path')
    parser.add_argument("--no-local-save", type=str2bool, default=False, help='no save checkpoints to local path for limited disk volume')
    parser.add_argument("--vq-model", type=str, choices=list(VQ_models.keys()), default="MaskAE-16")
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
    
    parser.add_argument("--disc-weight", type=float, default=0.01, help="discriminator loss weight for gan training")
    parser.add_argument("--disc-start", type=int, default=30000, help="iteration to start discriminator training and loss")
    parser.add_argument("--disc-dim", type=int, default=64, help="discriminator channel small dimension")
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
    parser.add_argument("--epochs", type=int, default=53)
    parser.add_argument("--optimizer", type=str, default='adamw')
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_warmup_epochs", type=int, default=1)
    parser.add_argument("--lr-scheduler", type=str, default='cosine', help=" (e.g., 'cosine', 'step')")
    parser.add_argument("--lr-warmup-steps", type=int, default=1000, help="warmup-step")
    parser.add_argument("--lr-min", type=float, default=1e-5, help="lr-min")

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
    parser.add_argument('--val-every', type=int, default=2000, help="Run validation every N steps")

    parser.add_argument("--ckpt-every", type=int, default=500)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--mixed-precision", type=str, default='bf16', choices=["none", "fp16", "bf16"]) 

    parser.add_argument("--enc-type", type=str, default="vit")
    parser.add_argument("--dec-type", type=str, default="vit")
    parser.add_argument("--num-latent-tokens", type=int, default=256)
    parser.add_argument("--encoder-model", type=str, default='vit_base_patch16_224', help='encoder model name')
    parser.add_argument("--decoder-model", type=str, default='vit_base_patch16_224', help='decoder model name')
    parser.add_argument("--encoder-tuning-method", type=str, default='full', help='tuning method for encoder', choices=['full', 'lora', 'frozen'])
    parser.add_argument("--decoder-tuning-method", type=str, default='full', help='tuning method for decoder', choices=['full', 'lora', 'frozen'])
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
    parser.add_argument("--aux-hog-dec", type=str2bool, default=True, help='aux decoder hog decoder')
    parser.add_argument("--aux-dino-decoder", type=str2bool, default=False, help='aux decoder dino decoder')
    parser.add_argument("--aux-clip-decoder", type=str2bool, default=False, help='aux decoder hog decoder')
    parser.add_argument("--aux-supcls-decoder", type=str2bool, default=False, help='aux decoder hog decoder')
    
    parser.add_argument("--enc-token-drop", type=float, default=0.25, help='encoder token drop')
    parser.add_argument("--enc-token-drop-max", type=float, default=0.2500001, help='maximum drop rate')
    parser.add_argument("--mask-decay-start-step", type=int, default=200000, help="mask-decay-start-step")
    parser.add_argument("--mask-decay-end-step", type=int, default=230000, help="mask-decay-end-step")
    
    args = parser.parse_args()
    
    if args.config is not None:
        with open(args.config, 'r', encoding='utf-8') as f:
            file_yaml = yaml.YAML()
            config_args = file_yaml.load(f)
            parser.set_defaults(**config_args)

    args = parser.parse_args()
    safe_main(main, args)
