# Modified from:
#   taming-transformers:  https://github.com/CompVis/taming-transformers
import functools
import torch
import torch.nn as nn
try:
    from kornia.filters import filter2d
except:
    pass


def Normalize(in_channels, norm_type='group'):
    assert norm_type in ['group', 'batch']
    if norm_type == 'group':
        return nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
    elif norm_type == 'batch':
        return nn.SyncBatchNorm(in_channels)


class NLayerDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator as in Pix2Pix
        --> see https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py
    """
    def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False):
        """Construct a PatchGAN discriminator
        Parameters:
            input_nc (int)  -- the number of channels in input images
            ndf (int)       -- the number of filters in the last conv layer
            n_layers (int)  -- the number of conv layers in the discriminator
            norm_layer      -- normalization layer
        """
        super(NLayerDiscriminator, self).__init__()

        kw = 3
        padw = 1
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** (n-1), 8)
            sequence += [
                Normalize(ndf * nf_mult_prev),
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** (n_layers-1), 8)
        sequence += [
            Normalize(ndf * nf_mult_prev),
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw),
            nn.LeakyReLU(0.2, True)
        ]

        sequence += [
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map
        
        self.main = nn.Sequential(*sequence)

        self.apply(self._init_weights)
    
    def _init_weights(self, module):    
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight.data, 0.0, 0.02)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight.data, 1.0, 0.02)
            nn.init.constant_(module.bias.data, 0)

    def forward(self, input):
        """Standard forward."""
        out = self.main(input)
        return out 
    


# --- ✅ NEW: Dual-Stream Discriminator ---
class DualStreamDiscriminator(nn.Module):
    """
    A dual-stream discriminator that processes HR and LR inputs separately
    before fusing them at the feature level.
    """
    def __init__(self, input_nc=4, ndf=64, n_layers=3):
        super(DualStreamDiscriminator, self).__init__()

        # --- Stream for HR (real/fake) images ---
        self.hr_stream = self._make_stream(input_nc, ndf, n_layers)
        
        # --- Stream for LR (conditional) images ---
        self.lr_stream = self._make_stream(input_nc, ndf, n_layers)

        # --- Fusion Head ---
        # The input channels are doubled because we concatenate features from both streams
        self.fusion_head = nn.Sequential(
            nn.Conv2d(ndf * 2 * (2 ** (n_layers - 1)), ndf * 8, kernel_size=4, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1)
        )

    def _make_stream(self, input_nc, ndf, n_layers):
        """Helper function to create a convolutional stream."""
        layers = [nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=False)]
        
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=False)
            ]
        return nn.Sequential(*layers)

    def forward(self, hr_image, lr_image):
        """
        Processes HR and LR images through their respective streams,
        fuses the features, and returns a single discrimination map.
        """
        # Get features from each stream
        hr_features = self.hr_stream(hr_image)
        lr_features = self.lr_stream(lr_image)
        
        # Concatenate features along the channel dimension
        fused_features = torch.cat([hr_features, lr_features], dim=1)
        
        # Pass fused features through the final head
        output = self.fusion_head(fused_features)
        
        return output