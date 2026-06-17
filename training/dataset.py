"""Instead of streaming images from dataset_tool.py, the dataset must be pre-packed into a pickle format. This file should contain a dictionary with two specific keys, 'hr_images' and 'lr_images', allowing all data to be loaded into memory at once to significantly speed up training."""

import os
import numpy as np
import zipfile
import PIL.Image
import json
import torch
import dnnlib

try:
    import pyspng
except ImportError:
    pyspng = None

from torch.utils.data import Dataset
import pickle

class PickleRSSRDataset(Dataset):
    def __init__(self,
                 path,
                 data_augmentation=False,
                 name=None,
                 raw_shape=None,
                 max_size=None,
                 use_labels=False, 
                 xflip=False,
                 random_seed=0,
                 cache=True, 
                 **kwargs
                 ):
        super().__init__()
        self.pickle_path = path
        self.data_augmentation = data_augmentation
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"Pickle file not found at: {path}")

        if not cache:
            raise ValueError("PickleRSSRDataset is designed for full in-memory caching. Please set `cache=True`.")

        print("Initializing PickleRSSRDataset (Full Cache Mode)...")
        print("Starting to cache the entire dataset into RAM. This may take a while...")

        with open(self.pickle_path, 'rb') as f:
            dataset_dict = pickle.load(f)
        
        hr_images_np = np.array(dataset_dict['hr_images'])
        lr_images_np = np.array(dataset_dict['lr_images'])

        del dataset_dict 

        self._raw_shape = list(hr_images_np.shape) 
        lr_shape_full = lr_images_np.shape   
        
        self.name = name if name is not None else os.path.splitext(os.path.basename(path))[0]
        self._label_shape = [4, lr_shape_full[2], lr_shape_full[3]]

        self._raw_idx = np.arange(self._raw_shape[0], dtype=np.int64)
        if (max_size is not None) and (self._raw_idx.size > max_size):
            np.random.RandomState(random_seed % (1 << 31)).shuffle(self._raw_idx)
            self._raw_idx = np.sort(self._raw_idx[:max_size])
        
        self._xflip = np.zeros(self._raw_idx.size, dtype=np.uint8)
        if xflip:
            self._raw_idx = np.tile(self._raw_idx, 2)
            self._xflip = np.concatenate([self._xflip, np.ones_like(self._xflip)])

        self.hr_images = torch.from_numpy(hr_images_np[self._raw_idx]).float()
        self.lr_images = torch.from_numpy(lr_images_np[self._raw_idx][:, :4, :, :]).float()
        
        print(f"Caching complete. Dataset '{self.name}' ({len(self)} samples) is now in RAM.")
        
        # Normalization parameters calculated from the dataset
        self.hr_mean = torch.tensor([0.16890605, 0.18224457, 0.19438939, 0.4016932], dtype=torch.float32).view(4, 1, 1)
        self.hr_std = torch.tensor([0.06145969, 0.0790754, 0.10066137, 0.20581774], dtype=torch.float32).view(4, 1, 1)
        self.lr_mean = torch.tensor([0.208315, 0.22913468, 0.20559166, 0.3994457], dtype=torch.float32).view(4, 1, 1)
        self.lr_std = torch.tensor([0.07882393, 0.1017404, 0.10180826, 0.20181204], dtype=torch.float32).view(4, 1, 1)

    def __len__(self):
        return self._raw_idx.size

    def __getitem__(self, idx):
        hr_image = self.hr_images[idx]
        lr_image = self.lr_images[idx]
        if self._xflip[idx]:
            hr_image = torch.flip(hr_image, dims=[2])
            lr_image = torch.flip(lr_image, dims=[2])

        hr_image = (hr_image - self.hr_mean) / self.hr_std
        lr_image = (lr_image - self.lr_mean) / self.lr_std
        if self.data_augmentation:
            if torch.rand(1) < 0.5:
                hr_image = torch.flip(hr_image, dims=[1])
                lr_image = torch.flip(lr_image, dims=[1])
            rot = torch.randint(0, 4, (1,)).item()
            if rot > 0:
                hr_image = torch.rot90(hr_image, rot, dims=[1, 2])
                lr_image = torch.rot90(lr_image, rot, dims=[1, 2])

        return hr_image.contiguous(), lr_image.contiguous()

    @property
    def image_shape(self): return list(self._raw_shape[1:])
    @property
    def num_channels(self): return self._raw_shape[1]
    @property
    def resolution(self): return self._raw_shape[2]
    @property
    def label_shape(self): return self._label_shape
    @property
    def has_labels(self): return True
    @property
    def label_dim(self): return 0
