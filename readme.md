# DSSC-MAE + LSIRCM

This repository provides the training code for DSSC-MAE and LSIRCM, supporting rapid generative super-resolution for cross-sensor remote sensing imagery.

## Structure

- `training/train_phase1stage1.py`: trains the HR DSSC-MAE tokenizer.
- `training/train_phase1stage2_alignment.py`: aligns the LR student encoder with the HR latent space.
- `train_lsircm.py`: trains LSIRCM using the trained DSSC-MAE tokenizer.
- `train_phase2lsircm.sh`: example distributed training script for Phase 2.

## Requirements

- Python 3.9+ (tested on 3.10.14)
- PyTorch >=2.0.0
- CUDA >=11.8
- timm >=0.9.0
- torchmetrics >=1.0.0
- lpips >=0.1.4
- rasterio 1.3.11
- click 8.1.7
- tqdm 4.66.5
- numpy 1.26.4
- pillow 10.4.0
- geomloss >=0.2.6

## Dataset

Prepare the dataset as a pickle file containing:

- `hr_images`
- `lr_images`

Expected format: `N x C x H x W`.

## Training

### Phase 1 Stage 1

Train the HR tokenizer:

```bash
torchrun --nproc_per_node=1 training/train_phase1stage1.py \
  --data-path /path/to/train.pkl \
  --data-path-val /path/to/val.pkl
```

### Phase 1 Stage 2

Align the LR encoder using the Stage 1 checkpoint:

```bash
torchrun --nproc_per_node=1 training/train_phase1stage2_alignment.py \
  --data-path /path/to/train.pkl \
  --data-path-val /path/to/val.pkl \
  --resume-ckpt /path/to/phase1_stage1_checkpoint.pt
```

### Phase 2

Train LSIRCM using the Phase 1 checkpoint:

```bash
bash train_phase2lsircm.sh 1 6010 
```

Outputs are saved under the configured result directories.

## Notes

Update dataset paths and checkpoint paths before training. For multi-GPU training, adjust `--nproc_per_node` or the GPU number in `train_phase2lsircm.sh`.

## Citation

If you find this work useful, please cite:

```bibtex
@ARTICLE{11534796,
  author={Mao, Yujie and He, Guojin and Wang, Guizhou and Yin, Ranyu and Zhang, Hongxuan and Chen, Ziying},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={From Dual-Stream Manifold-Aligned Tokenizer to Latent Sensor-Invariant Consistency Model: Rapid Generative Super-Resolution for Cross-Sensor Remote Sensing Imagery}, 
  year={2026},
  volume={64},
  number={},
  pages={5405322-5405322},
  keywords={Modeling;Image sensors;Training;Manifolds;Remote sensing;Superresolution;Trajectory;Diffusion models;Optimization;Standards;Cross-sensor;deep learning;latent consistency model (LCM);masked autoencoder (MAE);remote sensing;super-resolution (SR)},
  doi={10.1109/TGRS.2026.3696382}}
```
