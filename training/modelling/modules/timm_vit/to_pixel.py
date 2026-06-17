import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class SineLayer(nn.Module):
    """
    Paper: Implicit Neural Representation with Periodic Activ ation Function (SIREN)
    """

    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first

        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)

        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                            np.sqrt(6 / self.in_features) / self.omega_0)

    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

import torch
import torch.nn as nn
import math
from einops.layers.torch import Rearrange

# (如果您的代码中没有，请添加这个辅助模块)

# --- ✅ 新增：大核卷积块 ---
class LargeKernelConvBlock(nn.Module):
    """
    一个包含大核深度可分离卷积的残差块，并加入了 LayerScale 以增强训练稳定性。
    """
    def __init__(self, channels, kernel_size=7, init_values=1e-6):
        super().__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd."
        padding = kernel_size // 2
        
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(
                channels * 2, 
                channels * 2, 
                kernel_size=kernel_size, 
                padding=padding, 
                groups=channels * 2,
                padding_mode='reflect'
            ),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels, kernel_size=1)
        )
        
        # --- 关键修改：添加可学习的缩放因子 gamma (LayerScale) ---
        self.gamma = nn.Parameter(init_values * torch.ones(channels, 1, 1), requires_grad=True)
        # --- 修改结束 ---

    def forward(self, x):
        # --- 关键修改：在残差连接中应用 gamma ---
        return self.gamma * self.block(x)
        # --- 修改结束 ---


class ToPixel(nn.Module):
    def __init__(self, to_pixel='conv_head', img_size=256, in_channels=4, in_dim=512, patch_size=16) -> None:
        super().__init__()
        self.to_pixel_name = to_pixel
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.in_channels = in_channels
        if to_pixel == 'linear':
            self.model = nn.Linear(in_dim, in_channels * patch_size * patch_size)
        # --- 新增 conv_head 模式 ---
        elif to_pixel == 'conv_head':
            num_patches_per_dim = img_size // patch_size
            model_layers = [
                Rearrange('b (h w) c -> b c h w', h=num_patches_per_dim, w=num_patches_per_dim),
                nn.Conv2d(in_dim, in_dim, kernel_size=3, stride=1, padding=1),
                nn.GELU()
            ]

            num_upsamples = int(math.log2(patch_size))
            current_dim = in_dim

            for i in range(num_upsamples):
                next_dim = max(current_dim // 2, 32)
                
                model_layers.extend([
                    # 卷积层输出4倍目标通道数，为PixelShuffle做准备
                    nn.Conv2d(current_dim, next_dim * 4, kernel_size=3, stride=1, padding=1),
                    # PixelShuffle进行2倍上采样，并将通道数从 next_dim * 4 降为 next_dim
                    nn.PixelShuffle(2),
                    nn.GELU()
                ])
                current_dim = next_dim

            model_layers.append(
                nn.Conv2d(current_dim, in_channels, kernel_size=3, stride=1, padding=1)
            )
            
            self.model = nn.Sequential(*model_layers)
        # --- 新增结束 ---
        elif to_pixel == 'conv':
            num_patches_per_dim = img_size // patch_size  # e.g. 256//16 = 16
            self.model = nn.Sequential(
                # (B, L, C) -> (B, C, H, W) with H = W = num_patches_per_dim
                Rearrange('b (h w) c -> b c h w', h=num_patches_per_dim),
                
                # For example, first reduce dimension via a 1x1 conv from in_dim -> 128
                nn.Conv2d(in_dim, 128, kernel_size=1, stride=1),
                nn.ReLU(inplace=True),

                # Upsample from size (num_patches_per_dim) to a larger intermediate
                nn.Upsample(scale_factor=2, mode='nearest'),  
                nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),

                # Repeat upsampling until we reach the final resolution
                # For a 16x16 patch layout, we need 4x upsampling to reach 256
                #   16 -> 32 -> 64 -> 128 -> 256
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),

                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),

                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(16, in_channels, kernel_size=3, stride=1, padding=1),
            )
        elif to_pixel == 'siren':
            self.model = nn.Sequential(
                SineLayer(in_dim, in_dim * 2, is_first=True, omega_0=30.),
                SineLayer(in_dim * 2, img_size // patch_size * patch_size * in_channels, is_first=False, omega_0=30)
            )
        elif to_pixel == 'linear_conv':
            # 1. 先定义线性投影层
            self.model = nn.Linear(in_dim, in_channels * patch_size * patch_size)
            # self.linear_proj = nn.Linear(in_dim, in_channels * patch_size * patch_size)
            
            # 2. 再定义用于精修的几个大核卷积块
            self.conv_refine = nn.Sequential(
                LargeKernelConvBlock(in_channels, kernel_size=7, init_values=1e-6),
                LargeKernelConvBlock(in_channels, kernel_size=7, init_values=1e-6),
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, padding_mode='reflect') # 最终用一个小的 3x3 卷积进行微调
            )
            self.beta = nn.Parameter(torch.zeros(1))
            nn.init.zeros_(self.conv_refine[-1].weight)
            nn.init.zeros_(self.conv_refine[-1].bias)
        elif to_pixel == 'identity':
            self.model = nn.Identity()
        else:
            raise NotImplementedError

    def get_last_layer(self):
        if self.to_pixel_name == 'linear':
            return self.model.weight
        # --- 新增 conv_head 模式 ---
        elif self.to_pixel_name == 'conv_head':
            # 返回 PixelShuffle 之前的那个卷积层的权重
            return self.model[-2].weight
        # --- 新增结束 ---
        elif self.to_pixel_name == 'linear_conv':
            # 返回精修卷积块(conv_refine)中的最后一个卷积层(nn.Conv2d)的权重
            return self.conv_refine[-1].weight
        # --- 修改结束 ---
        elif self.to_pixel_name == 'siren':
            return self.model[1].linear.weight
        elif self.to_pixel_name == 'conv':
            return self.model[-1].weight
        else:
            return None

    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2 *4)
        imgs: (N, 4, H, W)
        """
        p = self.patch_size
        h = w = int(x.shape[1] ** .5)
        assert h * w == x.shape[1], print(h, w, x.shape[1])
        x = x.reshape(shape=(x.shape[0], h, w, p, p, 4))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], 4, h * p, h * p))
        return imgs

    def forward(self, x):
        if self.to_pixel_name == 'linear':
            x = self.model(x)
            x = self.unpatchify(x)
        elif self.to_pixel_name == 'siren':
            x = self.model(x)
            x = x.view(x.shape[0], self.in_channels, self.patch_size * int(self.num_patches ** 0.5),
                       self.patch_size * int(self.num_patches ** 0.5))
        # --- 新增 conv_head 模式 ---
        elif self.to_pixel_name == 'conv_head':
            # 因为重塑步骤(Rearrange)已经包含在self.model里了，所以直接调用即可
            x = self.model(x)
        # --- 新增结束 ---
        elif self.to_pixel_name == 'conv':
            x = self.model(x)
        elif self.to_pixel_name == 'linear_conv':
            # 1. 线性投影
            x = self.model(x)
            # 2. 变换为图像形状
            x = self.unpatchify(x)
            # 3. 通过卷积块进行精修
            x = x + self.conv_refine(x)
        # --- 新增结束 ---
        elif self.to_pixel_name == 'identity':
            pass
        return x