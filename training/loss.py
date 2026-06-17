import math

import torch
import torch.nn as nn
from torch_utils import persistence
from torch_utils import distributed as dist

#----------------------------------------------------------------------------
# Modified from Loss function proposed in the blog "Consistency Models Made Easy"

@persistence.persistent_class
class ECMLoss:
    def __init__(self, P_mean=-1.1, P_std=2.0, sigma_data=0.5, q=2, c=0.0, k=8.0, b=1.0, cut=4.0, adj='sigmoid', lambda_consistency=1.0):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        
        if adj == 'const':
            self.t_to_r = self.t_to_r_const
        elif adj == 'sigmoid':
            self.t_to_r = self.t_to_r_sigmoid
        else:
            raise ValueError(f'Unknow schedule type {adj}!')

        self.q = q
        self.stage = 0
        self.ratio = 0.
        
        self.k = k
        self.b = b

        self.c = c

        self.lambda_consistency = lambda_consistency
        self.l1_loss = torch.nn.L1Loss(reduction='none') # reduction='none'
        
        dist.print0(f'P_mean: {self.P_mean}, P_std: {self.P_std}, q: {self.q}, k {self.k}, b {self.b}, c: {self.c}')
        dist.print0(f'L1 Loss Lambda: {self.lambda_consistency}')

    def update_schedule(self, stage):
        self.stage = stage
        self.ratio = 1 - 1 / self.q ** (stage+1)

    def t_to_r_const(self, t):
        decay = 1 / self.q ** (self.stage+1)
        ratio = 1 - decay
        r = t * ratio
        return torch.clamp(r, min=0)

    def t_to_r_sigmoid(self, t):
        adj = 1 + self.k * torch.sigmoid(-self.b * t)
        decay = 1 / self.q ** (self.stage+1)
        ratio = 1 - decay * adj
        r = t * ratio
        return torch.clamp(r, min=0)
    

    def __call__(self, net, images, labels, augment_pipe=None):
        hr_images = images 
        lr_images = labels  

        with torch.no_grad():
            lr_upsampled = torch.nn.functional.interpolate(lr_images, size=hr_images.shape[2:], mode='bilinear', align_corners=False)

        y = hr_images - lr_upsampled

        sigma_min, sigma_max = 0.003, 80.0
        rnd_uniform = torch.rand([hr_images.shape[0], 1, 1, 1], device=hr_images.device)
        t = sigma_min * ((sigma_max / sigma_min) ** rnd_uniform)
        r = t / 2.0

        eps   = torch.randn_like(y)
        eps_t = eps * t
        eps_r = eps * r

        D_yt_residual = net(y + eps_t, t.squeeze(), class_labels=None, augment_labels=None, lr_image=lr_upsampled)

        with torch.no_grad():
            D_yr_residual = net(y + eps_r, r.squeeze(), class_labels=None, augment_labels=None, lr_image=lr_upsampled)

        loss_consistency_vec = (D_yt_residual - D_yr_residual) ** 2
        loss_consistency = torch.sum(loss_consistency_vec.reshape(loss_consistency_vec.shape[0], -1), dim=-1).sqrt()

        loss_l1 = self.l1_loss(D_yt_residual, y).mean(dim=[1, 2, 3])
        loss_consistency = (loss_consistency / ((t - r).flatten() + 1e-8))

        total_loss = loss_consistency + (self.lambda_l1 * loss_l1)

        return total_loss, loss_consistency, loss_l1


#Our proposed loss function to train stable LSIRCM
@persistence.persistent_class
class MAEResidualConsistencyLossDiT(ECMLoss):
    def __init__(self,
                 P_mean=-1.1, P_std=2.0, q=2, c=0.0, k=8.0, b=1.0,adj='sigmoid',
                 cut=4.0,
                 sigma_data=0.5,
                 kappa=1.0,
                 mask_ratio=0.0,
                 mask_prob=0.0,
                 lambda_consistency=1.0,
                 lambda_l2=1.0,
                 fidelity_sigma=0.5,
                 fidelity_order=12.0,
                 signal_decay_power=2.0,
                 **ecm_kwargs # 
                 ):
        super().__init__(P_mean, P_std, sigma_data, q, c, k, b, cut, adj, lambda_consistency)
        self.mask_ratio = mask_ratio
        self.mask_prob = mask_prob
        self.kappa = kappa
        self.lambda_consistency = lambda_consistency
        self.lambda_l2 = lambda_l2
        self.P_mean = P_mean
        self.P_std = P_std
        self.fidelity_sigma = fidelity_sigma
        self.fidelity_order = fidelity_order
        self.signal_decay_power = signal_decay_power
        
        self.l2_loss_fn = torch.nn.MSELoss(reduction='none')
    
    def get_high_order_edm_weight(self, t):
        t = t.clamp(min=1e-5)
        ratio = t / self.fidelity_sigma
        ratio_pow = ratio ** self.fidelity_order
        w = 1.0 / (1.0 + ratio_pow)
        return w
    
    def __call__(self, net, mae_model,images, labels, augment_pipe=None):
        hr_images = images 
        lr_images = labels 
        dit_model = net

        condition,_,_,_ = mae_model.sr_encode(lr_images)

        z_hr,_,_,_ = mae_model.encode(hr_images)
        
        y = z_hr - condition

        sr_coarse_cond = condition

        rnd_normal = torch.randn([z_hr.shape[0], 1, 1], device=z_hr.device)
        t = (rnd_normal * self.P_std + self.P_mean).exp()
        r = self.t_to_r(t)

        eps = torch.randn_like(y)
        eps_t = eps * t * self.kappa
        eps_r = eps * r * self.kappa
        y_t =  y + eps_t 
        y_r =  y + eps_r


        rng_state = torch.cuda.get_rng_state()
        D_yt_residual = dit_model(y_t, t.squeeze(), class_labels=None, lr_image=sr_coarse_cond)

        if r.max() > 0:
            torch.cuda.set_rng_state(rng_state)
            with torch.no_grad():
                D_yr_residual = dit_model(y_r, r.squeeze(), class_labels=None, lr_image=sr_coarse_cond)
            mask = r > 0
            D_yr_residual = torch.nan_to_num(D_yr_residual)
            D_yr_residual = mask * D_yr_residual + (~mask) * y
        else:
            D_yr_residual = y

        loss_consistency_vec = (D_yt_residual - D_yr_residual) ** 2
        loss_consistency = loss_consistency_vec.reshape(loss_consistency_vec.shape[0], -1).sum(dim=-1)
        loss_consistency = torch.sqrt(loss_consistency.clamp(min=1e-8))
        diff = (t - r).flatten() + 1e-8
        loss_consistency = (loss_consistency / diff)
        weighted_consistency = self.lambda_consistency * loss_consistency 

        t_val = t.flatten()
        aux_weight = self.get_high_order_edm_weight(t_val)
        loss_l2 = self.lambda_l2 *  (self.l2_loss_fn(D_yt_residual, y).mean(dim=[1, 2])* aux_weight )
        total_loss = weighted_consistency + loss_l2

        return total_loss, weighted_consistency, loss_l2