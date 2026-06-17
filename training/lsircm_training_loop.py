# Modified from:
#   ECT: https://github.com/locuslab/ect
import os
import time
import copy
import json
import pickle
import psutil
import functools
import PIL.Image
import numpy as np
import torch
import dnnlib
from torch_utils import distributed as dist
from torch_utils import training_stats
from torch_utils import misc
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
import torch.nn as nn

from metrics import metric_main

from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

from lpips import LPIPS

from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.image import ErrorRelativeGlobalDimensionlessSynthesis as ERGAS
from torchmetrics.image.fid import FrechetInceptionDistance
import gc
def download_dists_weights(path):
    import requests
    url = "https://github.com/dingkeyan93/DISTS/raw/master/DISTS_pytorch/weights.pt"
    try:
        if dist.get_rank() == 0:
            print(f"Downloading DISTS weights to {path}...")
            r = requests.get(url)
            with open(path, 'wb') as f:
                f.write(r.content)
        if dist.is_initialized():
            dist.barrier()
    except Exception as e:
        print(f"Failed to download DISTS weights: {e}")


import rasterio
from rasterio.transform import from_origin 
import random

import torchmetrics.functional as tmf 
from rasterio.transform import from_origin
import rasterio


@torch.no_grad()
def run_sr_evaluation(net, mae_model, dataset, device, batch_gpu, kappa=1.00, num_samples=256, scale_factor=8, save_dir=None, max_save_count=100):
    num_samples = len(dataset)
    dist.print0(f'Running SR evaluation for {num_samples} samples...')

    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    ergas_metric = ERGAS(ratio=scale_factor).to(device)
    lpips_metric = LPIPS(net='alex').to(device)
    fid_metric = FrechetInceptionDistance(feature=2048, sync_on_compute=False).to(device)

    dists_metric = None
    try:
        import pyiqa
        dists_metric = pyiqa.create_metric('dists', device=device, as_loss=True)
    except ImportError:
        try:
            from DISTS_pytorch import DISTS
            dists_metric = DISTS(load_weights=False).to(device)
            weights_path = os.path.expanduser("~/.cache/dists_weights.pt")
            if not os.path.exists(weights_path):
                os.makedirs(os.path.dirname(weights_path), exist_ok=True)
            if os.path.exists(weights_path):
                dists_metric.load_state_dict(torch.load(weights_path, map_location=device))
            else:
                dists_metric = None
        except Exception:
            dists_metric = None

    dataloader = torch.utils.data.DataLoader(dataset=dataset, batch_size=batch_gpu, shuffle=False)

    hr_mean = dataset.hr_mean.to(device).to(torch.float32)
    hr_std = dataset.hr_std.to(device).to(torch.float32)
    psnr_scores = []
    ssim_scores = []
    lpips_scores = []
    dists_scores = [] 

    with torch.no_grad():
        sample_hr, _ = next(iter(torch.utils.data.DataLoader(dataset, batch_size=1)))
        sample_hr = sample_hr.to(device, dtype=torch.float32)
        z_labels_template, _, _, _ = mae_model.encode(sample_hr)

    indices_to_save = set()
    log_file_path = None

    if save_dir and dist.get_rank() == 0 and rasterio is not None:
        os.makedirs(save_dir, exist_ok=True)
        indices_to_save = set(random.sample(range(num_samples), min(num_samples, max_save_count)))
        log_file_path = os.path.join(save_dir, "log.txt")
        with open(log_file_path, "w") as f:
            f.write("Index,PSNR,SSIM,LPIPS,DISTS\n") 

    current_global_idx = 0 
    pbar = tqdm(dataloader, desc="SR Eval", disable=(dist.get_rank() != 0))
    
    for hr_images, lr_images in pbar:
        curr_batch_size = hr_images.size(0)
        hr_images = hr_images.to(device)
        lr_images = lr_images.to(device)

        latents = torch.randn(curr_batch_size, *z_labels_template.shape[1:], device=device)
        sr_images = generator_fn(net, mae_model, latents, lr_images, kappa=kappa)

        sr_images = sr_images.to(torch.float32)
        hr_images = hr_images.to(torch.float32)
        sr_images_01 = (sr_images * hr_std + hr_mean).clamp(0, 1)
        hr_images_01 = (hr_images * hr_std + hr_mean).clamp(0, 1)

        batch_psnr = psnr_metric(sr_images_01, hr_images_01)
        psnr_scores.append(batch_psnr.item())

        batch_ssim = ssim_metric(sr_images_01, hr_images_01)
        ssim_scores.append(batch_ssim.item())

        sr_rgb_01 = sr_images_01[:, [2, 1, 0], :, :]
        hr_rgb_01 = hr_images_01[:, [2, 1, 0], :, :]
        
        sr_lpips_input = (sr_rgb_01 * 2.0 - 1.0).clamp(-1, 1)
        hr_lpips_input = (hr_rgb_01 * 2.0 - 1.0).clamp(-1, 1)
        batch_lpips = lpips_metric(sr_lpips_input, hr_lpips_input)
        lpips_scores.append(batch_lpips.mean().item())

        batch_dists = None
        if dists_metric is not None:
            batch_dists = dists_metric(sr_rgb_01, hr_rgb_01)
            if batch_dists.ndim == 0:
                dists_scores.append(batch_dists.item())
            else:
                dists_scores.append(batch_dists.mean().item())

        sr_rgb_uint8 = (sr_rgb_01 * 255).byte()
        hr_rgb_uint8 = (hr_rgb_01 * 255).byte()
        fid_metric.update(hr_rgb_uint8, real=True)
        fid_metric.update(sr_rgb_uint8, real=False)

        
        if dist.get_rank() == 0 and log_file_path:
            per_img_psnr = tmf.peak_signal_noise_ratio(
                sr_images_01, hr_images_01, data_range=1.0, reduction='none', dim=(1, 2, 3)
            )
            per_img_ssim = tmf.structural_similarity_index_measure(
                sr_images_01, hr_images_01, data_range=1.0, reduction='none'
            )
            
            per_img_lpips = batch_lpips.detach().view(-1)
            
            per_img_dists_list = []
            if dists_metric is not None:
                is_scalar_dists = (batch_dists.ndim == 0 or batch_dists.numel() == 1)
                
                if not is_scalar_dists and batch_dists.numel() == curr_batch_size:
                    per_img_dists_list = batch_dists.detach().view(-1).tolist()
                else:
                    for i in range(curr_batch_size):
                        val = dists_metric(sr_rgb_01[i:i+1], hr_rgb_01[i:i+1])
                        per_img_dists_list.append(val.item())
            
            log_lines = []
            for i in range(curr_batch_size):
                idx = current_global_idx + i
                p_val = per_img_psnr[i].item()
                s_val = per_img_ssim[i].item()
                l_val = per_img_lpips[i].item()
                d_val = per_img_dists_list[i] if (dists_metric is not None and i < len(per_img_dists_list)) else 0.0
                
                log_lines.append(f"{idx},{p_val:.4f},{s_val:.4f},{l_val:.4f},{d_val:.4f}\n")
            
            with open(log_file_path, "a") as f:
                f.writelines(log_lines)

        if dist.get_rank() == 0 and save_dir and rasterio is not None:
            batch_indices = range(current_global_idx, current_global_idx + curr_batch_size)
            intersection = indices_to_save.intersection(batch_indices)
            
            if intersection:
                sr_batch_np = sr_images_01.cpu().numpy()
                hr_batch_np = hr_images_01.cpu().numpy()
                
                for b_i, global_i in enumerate(batch_indices):
                    if global_i in intersection:
                        sr_np = sr_batch_np[b_i]
                        hr_np = hr_batch_np[b_i]

                        sr_uint16 = np.clip(np.round(sr_np * 4095), 0, 4095).astype(np.uint16)
                        hr_uint16 = np.clip(np.round(hr_np * 4095), 0, 4095).astype(np.uint16)

                        H, W = sr_uint16.shape[1], sr_uint16.shape[2]
                        transform = from_origin(0, 0, 1, 1)

                        sr_path = os.path.join(save_dir, f"{global_i:03d}_SR.tif")
                        hr_path = os.path.join(save_dir, f"{global_i:03d}_GT.tif")

                        try:
                            with rasterio.open(sr_path, "w", driver="GTiff", height=H, width=W, count=4, dtype="uint16", transform=transform) as dst:
                                dst.write(sr_uint16)
                            with rasterio.open(hr_path, "w", driver="GTiff", height=H, width=W, count=4, dtype="uint16", transform=transform) as dst:
                                dst.write(hr_uint16)
                        except Exception as e:
                            print(f"Error saving image {global_i}: {e}")

        current_global_idx += curr_batch_size

        del sr_lpips_input, hr_lpips_input, sr_rgb_01, hr_rgb_01
        del sr_images_01, hr_images_01, sr_images, hr_images, lr_images, latents
        torch.cuda.empty_cache()
        gc.collect()

    final_psnr = sum(psnr_scores) / len(psnr_scores)
    final_ssim = sum(ssim_scores) / len(ssim_scores)
    final_lpips = sum(lpips_scores) / len(lpips_scores)
    final_dists = sum(dists_scores) / len(dists_scores) if dists_scores else 0.0
    final_fid = fid_metric.compute().item()

    dist.print0(f'Eval Results: PSNR: {final_psnr:.4f}, SSIM: {final_ssim:.4f}, '
                f'LPIPS: {final_lpips:.4f}, '
                f'DISTS: {final_dists:.4f}, FID: {final_fid:.4f}')

    results = {
        'psnr': final_psnr, 
        'ssim': final_ssim, 
        'lpips': final_lpips,
        'dists': final_dists,
        'fid': final_fid
    }
    return results


def setup_snapshot_image_grid(training_set, random_seed=2025):
    rnd = np.random.RandomState(random_seed)
    gw, gh = 4, 2
    all_indices = list(range(len(training_set)))
    rnd.shuffle(all_indices)
    grid_indices = all_indices[:gw * gh]
    images, labels = zip(*[training_set[i] for i in grid_indices])

    return (gw, gh), np.stack(images), np.stack(labels)
  
def save_image_grid(img, fname, drange, grid_size):
    lo, hi = drange
    img = np.asarray(img, dtype=np.float32)
    img = (img - lo) * (255 / (hi - lo))
    img = np.rint(img).clip(0, 255).astype(np.uint8)

    gw, gh = grid_size
    _N, C, H, W = img.shape

    if C > 3:
        img = img[:, :3, :, :]
        C = 3

    img = img.reshape(gh, gw, C, H, W)
    img = img.transpose(0, 3, 1, 4, 2)
    img = img.reshape(gh * H, gw * W, C)


    assert C in [1, 3, 4]
    if C == 1:
        PIL.Image.fromarray(img[:, :, 0], 'L').save(fname)
    if C == 3:
        PIL.Image.fromarray(img, 'RGB').save(fname)
    if C == 4:
        PIL.Image.fromarray(img[:,:,0:3], 'RGB').save(fname)


import torch
import torch.nn.functional as F

def random_patch_masking(x, mask_ratio=0.25, patch_size=16):
    B, C, H, W = x.shape
    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    num_patches = num_patches_h * num_patches_w
    noise = torch.rand(B, num_patches, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    num_keep = int(num_patches * (1 - mask_ratio))
    mask = torch.ones(B, num_patches, device=x.device)
    mask[:, num_keep:] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    mask = mask.reshape(B, 1, num_patches_h, num_patches_w)
    mask = F.interpolate(mask.float(), size=(H, W), mode='nearest')
    masked_x = x * mask
    
    return masked_x

@torch.no_grad()
def generator_fn(
    net,  
    mae_model,
    latents,   
    lr_image,   
    class_labels=None,
    t_max=80,
    mid_t=None,
    kappa=1.00,
    global_mean=0,
    global_std=1.0,
):
    net.eval()
    mae_model.eval()

    condition, _, _,_ = mae_model.sr_encode(lr_image)  

    mid_t = [] if mid_t is None else mid_t
    t_steps = torch.tensor([t_max] + list(mid_t), dtype=torch.float64, device=latents.device)
    if hasattr(net, 'round_sigma'):
        t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])
    else:
        t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

    x = latents.to(torch.float64) * t_steps[0] *kappa 
    for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
        predicted_residual_norm = net(x, t_cur, class_labels, lr_image=condition)
        x = predicted_residual_norm
        if t_next == 0:
            x = predicted_residual_norm
            break
        x = x + t_next * torch.randn_like(x) *kappa

    predicted_residual_norm = x
    predicted_residual = predicted_residual_norm * global_std + global_mean
    final_latent_hr = predicted_residual + condition
    final_hr_image = mae_model.decode(final_latent_hr)

    return final_hr_image



def training_loop(
    run_dir             = '.',      # Output directory.
    training_set        = None,
    dataset_kwargs      = {},       # Options for training set.
    validation_set_kwargs = {}, 
    data_loader_kwargs  = {},       # Options for torch.utils.data.DataLoader.
    network_kwargs      = {},       # Options for model and preconditioning.
    mae_model           = None,     # pretrained mae
    latent_dim          = 256,
    loss_kwargs         = {},       # Options for loss function.
    optimizer_kwargs    = {},       # Options for optimizer.
    augment_kwargs      = None,     # Options for augmentation pipeline, None = disable.
    seed                = 0,        # Global random seed.
    batch_size          = 512,      # Total batch size for one training iteration.
    batch_gpu           = None,     # Limit batch size per GPU, None = no limit.
    total_kimg          = 100000,   # Training duration, measured in thousands of training images.
    ema_beta            = 0.9999,   # EMA decay rate. Overwritten by ema_halflife_kimg.
    ema_halflife_kimg   = None,     # Half-life of the exponential moving average (EMA) of model weights.
    ema_rampup_ratio    = None,     # EMA ramp-up coefficient, None = no rampup.
    lr_rampup_kimg      = 0,        # Learning rate ramp-up duration.
    loss_scaling        = 1,        # Loss scaling factor for reducing FP16 under/overflows.
    kimg_per_tick       = 50,       # Interval of progress prints.
    snapshot_ticks      = 5,      # How often to save network snapshots, None = disable.
    state_dump_ticks    = 500,      # How often to dump training state, None = disable.
    ckpt_ticks          = 100,      # How often to save latest checkpoints, None = disable.
    sample_ticks        = 50,       # How often to sample images, None = disable.
    eval_ticks          = 500,      # How often to evaluate models, None = disable.
    double_ticks        = 500,      # How often to evaluate models, None = disable.
    resume_pkl          = None,     # Start from the given network snapshot, None = random initialization.
    resume_state_dump   = None,     # Start from the given training state, None = reset training state.
    resume_tick         = 0,        # Start from the given training progress.
    mid_t               = None,     # Intermediate t for few-step generation.
    metrics             = None,     # Metrics for evaluation.
    cudnn_benchmark     = True,     # Enable torch.backends.cudnn.benchmark
    enable_tf32         = False,     # Enable tf32 for A100/H100 GPUs
    device              = torch.device('cuda'),
):
    start_time = time.time()
    np.random.seed((seed * dist.get_world_size() + dist.get_rank()) % (1 << 31))
    torch.manual_seed(np.random.randint(1 << 31))
    torch.backends.cudnn.benchmark = cudnn_benchmark

    dist.print0(f'Enable tf32: {enable_tf32}')
    torch.backends.cudnn.allow_tf32 = enable_tf32
    torch.backends.cuda.matmul.allow_tf32 = enable_tf32
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = enable_tf32

    batch_gpu_total = batch_size // dist.get_world_size()
    if batch_gpu is None or batch_gpu > batch_gpu_total:
        batch_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_gpu
    assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()

    dist.print0('Loading dataset...')
    if training_set is not None:
        dataset_obj = training_set 
    else:
        dataset_obj = dnnlib.util.construct_class_by_name(**dataset_kwargs) # subclass of training.dataset.Dataset
    validation_set_obj = None
    if validation_set_kwargs and validation_set_kwargs.get('class_name'):
        dist.print0('Loading validation set...')
        validation_set_obj = dnnlib.util.construct_class_by_name(**validation_set_kwargs)
    dataset_sampler = misc.InfiniteSampler(dataset=dataset_obj, rank=dist.get_rank(), num_replicas=dist.get_world_size(), seed=seed)
    dataset_iterator = iter(torch.utils.data.DataLoader(dataset=dataset_obj, sampler=dataset_sampler, batch_size=batch_gpu, **data_loader_kwargs))

    dist.print0('Constructing Stage 2 U-Net model...')


    if hasattr(mae_model.encoder, "patch_size"):
        patch_size = mae_model.encoder.patch_size
    elif hasattr(mae_model.encoder, "patch_embedder"):
        patch_size = mae_model.encoder.patch_embedder.patch_size
    else:
        patch_size = 16  



    interface_kwargs = dict(
        img_resolution=int(dataset_obj.resolution / patch_size), 
        img_channels=latent_dim,        
         label_dim=dataset_obj.label_dim          
    )
    print(interface_kwargs)

    net = dnnlib.util.construct_class_by_name(**network_kwargs, **interface_kwargs) 
    net.train().requires_grad_(True).to(device)

    mae_model.eval().requires_grad_(False).to(device)

    dist.print0('Setting up loss function...')
    loss_kwargs.mae_model = mae_model
    loss_fn = dnnlib.util.construct_class_by_name(**loss_kwargs)

    dist.print0('Setting up optimizer...')
    optimizer = dnnlib.util.construct_class_by_name(params=net.parameters(), **optimizer_kwargs)
    scaler = GradScaler(enabled=(network_kwargs.get('use_fp16', False)))

    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device], broadcast_buffers=False,find_unused_parameters=True)
    
    dist.print0('Setting up DDP...')
    ema = copy.deepcopy(net).eval().requires_grad_(False)


    augment_pipe = dnnlib.util.construct_class_by_name(**augment_kwargs) if augment_kwargs is not None else None # training.augment.AugmentPipe
    gen_kappa = getattr(loss_fn, 'kappa',1.00) 

    if dist.get_rank() == 0:

        try:
            img_resolution = training_set.patch_size 
            img_channels = 4  
        except AttributeError as e:
            dist.print0(f"Error: Could not find dataset attributes (.patch_size, .num_channels). {e}")
            dist.print0("Falling back to hardcoded defaults (256, 4). PLEASE VERIFY YOUR DATASET CLASS.")
            img_resolution = 256 
            img_channels = 4   
        with torch.no_grad():
            images = torch.zeros([batch_gpu, img_channels, img_resolution, img_resolution], device=device)
            sigma = torch.ones([batch_gpu], device=device)
            labels = torch.zeros([batch_gpu, net.label_dim], device=device)

    if resume_pkl is not None:
        dist.print0(f'Loading network weights from "{resume_pkl}"...')
        if dist.get_rank() != 0:
            torch.distributed.barrier()
        try:
            data = torch.load(resume_pkl, map_location=torch.device('cpu'))
            
            state_dict = None
            if isinstance(data, dict):
                if 'ema_state_dict' in data:
                    dist.print0("Found 'ema_state_dict' key, loading EMA weights...")
                    state_dict = data['ema_state_dict']
                elif 'net_state_dict' in data:
                    dist.print0("Found 'net_state_dict' key, loading Net weights...")
                    state_dict = data['net_state_dict']
                elif 'ema' in data: 
                    state_dict = data['ema']
                    if isinstance(state_dict, torch.nn.Module):
                         state_dict = state_dict.state_dict()
                elif 'net' in data: 
                    state_dict = data['net']
                    if isinstance(state_dict, torch.nn.Module):
                         state_dict = state_dict.state_dict()
                else:
                    state_dict = data
            else:
                dist.print0("Loaded data is not a dict, assuming it is the state_dict itself...")
                state_dict = data

            if any(k.startswith('module.') for k in state_dict.keys()):
                dist.print0("Removing 'module.' prefix from loaded state_dict keys...")
                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

            
            target_net = net.module if hasattr(net, 'module') else net
            missing, unexpected = target_net.load_state_dict(state_dict, strict=False)
            if len(missing) > 0:
                dist.print0(f"[Warning] Missing keys in net: {missing}")
            
            target_ema = ema.module if hasattr(ema, 'module') else ema
            target_ema.load_state_dict(state_dict, strict=False)

            dist.print0("Network weights loaded successfully.")
            
            del data, state_dict

        except Exception as e:
            dist.print0(f"[Error] Failed to load snapshot: {e}")
            raise e

        if dist.get_rank() == 0:
            torch.distributed.barrier()

            
    if dist.get_rank() == 0:
        map_label = getattr(net, "map_label", None)
        print("DEBUG map_label:", map_label)
        if map_label is not None:
            print("DEBUG map_label.weight is None?", getattr(map_label, "weight", None) is None)



    if resume_state_dump:
        dist.print0(f'Loading training state from "{resume_state_dump}"...')
        data = torch.load(resume_state_dump, map_location=torch.device('cpu'))
        misc.copy_params_and_buffers(src_module=data['net'], dst_module=net, require_all=True)
        optimizer.load_state_dict(data['optimizer_state'])
        del data 
    grid_size = None
    grid_z = None
    grid_c = None
        
    if dist.get_rank() == 0:
        dist.print0('Exporting sample images...')
        grid_size, images, labels = setup_snapshot_image_grid(training_set=dataset_obj)
        save_image_grid(images, os.path.join(run_dir, 'data.png'), drange=[-1.5,1.5], grid_size=grid_size)

        with torch.cuda.amp.autocast(enabled=False):
            with torch.no_grad():
                labels_tensor = torch.from_numpy(labels).to(device)
                
                lr_upsampled = torch.nn.functional.interpolate(labels_tensor, size=images.shape[2:], mode='bilinear', align_corners=False)
                z_labels,_,_,_= mae_model.sr_encode(labels_tensor)
            save_image_grid(lr_upsampled.cpu(), os.path.join(run_dir, 'lr_upsampled.png'), drange=[-1.5,1.5], grid_size=grid_size)
            batch_size_vis = z_labels.shape[0]  
            L = ema.sequence_length            
            C_out = ema.embed_dim   
            
            grid_z = torch.randn([batch_size_vis, L, C_out], device=device) 

            grid_z = grid_z.split(batch_gpu)
            
            grid_c = torch.from_numpy(labels).to(device)
            grid_c = grid_c.split(batch_gpu)
            
            images = [generator_fn(ema, mae_model, z, c,kappa=gen_kappa).cpu() for z, c in zip(grid_z, grid_c)]
            images = torch.cat(images).numpy()
            save_image_grid(images, os.path.join(run_dir, 'model_init.png'), drange=[-1.5,1.5], grid_size=grid_size)
                
            eval_results = run_sr_evaluation(
                    net=ema, 
                    mae_model=mae_model,
                    dataset=validation_set_obj,  
                    device=device, 
                    batch_gpu=batch_gpu,
                    kappa=gen_kappa
                )
            del images

    # Train.
    dist.print0(f'Training for {total_kimg} kimg...')
    dist.print0()
    cur_nimg = resume_tick * kimg_per_tick * 1000
    cur_tick = resume_tick
    tick_start_nimg = cur_nimg
    tick_start_time = time.time()
    maintenance_time = tick_start_time - start_time
    dist.update_progress(cur_nimg / 1000, total_kimg)
    stats_jsonl = None

    dist.print0(f'Reduce dt every {double_ticks} ticks.')
    
    def update_scheduler(loss_fn):
        loss_fn.update_schedule(stage)
        dist.print0(f'Update scheduler at {cur_tick} ticks, {cur_nimg / 1e3} kimg, ratio {loss_fn.ratio}')
        
    stage = cur_tick // double_ticks
    update_scheduler(loss_fn)

    total_steps = (total_kimg * 1000) // batch_size
    initial_steps = (cur_nimg) // batch_size

    pbar = tqdm(total=total_steps, initial=initial_steps, desc="Training", unit="step", disable=(dist.get_rank() != 0), leave=True)

    while True:
        for round_idx in range(num_accumulation_rounds):
            with misc.ddp_sync(ddp, (round_idx == num_accumulation_rounds - 1)):
                hr_images, lr_images = next(dataset_iterator)
                hr_images = hr_images.to(device).to(torch.float32)
                lr_images = lr_images.to(device).to(torch.float32)

                lr_upsampled = F.interpolate(lr_images, size=hr_images.shape[2:], mode='bilinear', align_corners=False)
                
                with autocast(enabled=(network_kwargs.get('use_fp16', False))):
                    loss, loss_c, loss_l1 = loss_fn(net=ddp, mae_model=mae_model, images=hr_images, labels=lr_images , augment_pipe=augment_pipe)
                    
                if dist.get_rank() == 0:
                    postfix_dict = {
                        'total_loss': f'{loss.mean().item():.4f}',
                        'consistency': f'{loss_c.mean().item():.4f}',
                        'L1': f'{loss_l1.mean().item():.4f}',
                    }
                    pbar.set_postfix(postfix_dict)

                training_stats.report('Loss/loss', loss)
                scaler.scale(loss.mean()).backward()

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(ddp.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True) 

        
        progress = cur_nimg / (total_kimg * 1000)

        if lr_rampup_kimg > 0 and cur_nimg < lr_rampup_kimg * 1000:
            lr_multiplier = cur_nimg / (lr_rampup_kimg * 1000)
        else:

            decay_progress = (progress - (lr_rampup_kimg / total_kimg)) / (1 - (lr_rampup_kimg / total_kimg))
            lr_multiplier = 0.5 * (1 + np.cos(np.pi * decay_progress))

        for g in optimizer.param_groups:
            g['lr'] = optimizer_kwargs['lr'] * lr_multiplier

        
        for param in net.parameters():
            if param.grad is not None:
                torch.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)
        optimizer.step()


        pbar.update(1)

        if ema_halflife_kimg is not None:
            ema_halflife_nimg = ema_halflife_kimg * 1000
            if ema_rampup_ratio is not None:
                ema_halflife_nimg = min(ema_halflife_nimg, cur_nimg * ema_rampup_ratio)
            ema_beta = 0.5 ** (batch_size / max(ema_halflife_nimg, 1e-8))
        for p_ema, p_net in zip(ema.parameters(), net.parameters()):
            p_ema.copy_(p_net.detach().lerp(p_ema, ema_beta))

        cur_nimg += batch_size
        done = (cur_nimg >= total_kimg * 1000)
        if (not done) and (cur_tick != 0) and (cur_nimg < tick_start_nimg + kimg_per_tick * 1000):
            continue


        tick_end_time = time.time()
        fields = []
        fields += [f"tick {training_stats.report0('Progress/tick', cur_tick):<5d}"]
        fields += [f"kimg {training_stats.report0('Progress/kimg', cur_nimg / 1e3):<9.1f}"]
        fields += [f"loss {training_stats.default_collector['Loss/loss']:<9.5f}"]
        fields += [f"time {dnnlib.util.format_time(training_stats.report0('Timing/total_sec', tick_end_time - start_time)):<12s}"]
        fields += [f"sec/tick {training_stats.report0('Timing/sec_per_tick', tick_end_time - tick_start_time):<7.1f}"]
        fields += [f"sec/kimg {training_stats.report0('Timing/sec_per_kimg', (tick_end_time - tick_start_time) / (cur_nimg - tick_start_nimg) * 1e3):<7.2f}"]
        fields += [f"maintenance {training_stats.report0('Timing/maintenance_sec', maintenance_time):<6.1f}"]
        fields += [f"cpumem {training_stats.report0('Resources/cpu_mem_gb', psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}"]
        fields += [f"gpumem {training_stats.report0('Resources/peak_gpu_mem_gb', torch.cuda.max_memory_allocated(device) / 2**30):<6.2f}"]
        fields += [f"reserved {training_stats.report0('Resources/peak_gpu_mem_reserved_gb', torch.cuda.max_memory_reserved(device) / 2**30):<6.2f}"]
        torch.cuda.reset_peak_memory_stats()
        dist.print0(' '.join(fields))

        if (not done) and dist.should_stop():
            done = True
            dist.print0()
            dist.print0('Aborting...')



        snapshot_data = None
        if (snapshot_ticks is not None and cur_tick % snapshot_ticks == 0) or \
           (ckpt_ticks is not None and cur_tick % ckpt_ticks == 0):
            
            snapshot_data = {
                'ema_state_dict': ema.state_dict(), 
                'net_state_dict': net.state_dict(),  
                'network_kwargs': network_kwargs,  
                'loss_fn_state_dict': loss_fn.state_dict() if hasattr(loss_fn, 'state_dict') else None,
                'augment_pipe_state_dict': augment_pipe.state_dict() if hasattr(augment_pipe, 'state_dict') else None,
                'cur_tick': cur_tick
            }


        if (snapshot_ticks is not None) and (cur_tick % snapshot_ticks == 0) and cur_tick != 0:
            if dist.get_rank() == 0:
                snapshot_path = os.path.join(run_dir, f'network-snapshot-{cur_tick:06d}.pt')
                torch.save(snapshot_data, snapshot_path)
                print(f'Saved snapshot to {snapshot_path}')


        if (ckpt_ticks is not None) and (done or cur_tick % ckpt_ticks == 0) and cur_tick != 0:
            if dist.get_rank() == 0:
                dist.print0(f'Save the latest checkpoint at {cur_tick:06d} img...')
                
                latest_path = os.path.join(run_dir, 'network-snapshot-latest.pt')
                torch.save(snapshot_data, latest_path)

                torch.save(
                    dict(net=net, optimizer_state=optimizer.state_dict()), 
                    os.path.join(run_dir, 'training-state-latest.pt')
                )
        
        del snapshot_data 

        if (sample_ticks is not None) and (done or cur_tick % sample_ticks == 0) and dist.get_rank() == 0:
            dist.print0('Exporting sample images...')
            images = [generator_fn(ema, mae_model, z, c,kappa=gen_kappa).cpu() for z, c in zip(grid_z, grid_c)]
            images = torch.cat(images).numpy()
            save_image_grid(images, os.path.join(run_dir, f'{cur_tick:06d}.png'), drange=[-1.5,1.5], grid_size=grid_size)
            del images
    
        if (eval_ticks is not None) and (done or cur_tick % eval_ticks == 0) and cur_tick > 0:
            dist.print0('Evaluating model...')

            eval_set = validation_set_obj if validation_set_obj is not None else dataset_obj
            dist.print0(f'Using {eval_set.__class__.__name__} for evaluation.')
            eval_results = run_sr_evaluation(
                net=ema, 
                mae_model=mae_model,
                dataset=eval_set, 
                device=device, 
                batch_gpu=batch_gpu,
                kappa=gen_kappa
            )

            if dist.get_rank() == 0:
                for key, value in eval_results.items():
                    training_stats.report(f'Metrics/{key}', value)
       
        training_stats.default_collector.update()
        if dist.get_rank() == 0:
            if stats_jsonl is None:
                stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'at')
            stats_jsonl.write(json.dumps(dict(training_stats.default_collector.as_dict(), timestamp=time.time())) + '\n')
            stats_jsonl.flush()
        dist.update_progress(cur_nimg / 1000, total_kimg)

        cur_tick += 1
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        maintenance_time = tick_start_time - tick_end_time
        if done:
            break
        
        new_stage = (cur_tick-1) // double_ticks
        if new_stage > stage:
            stage = new_stage
            update_scheduler(loss_fn)

    pbar.close()
    dist.print0()
    dist.print0('Exiting...')
