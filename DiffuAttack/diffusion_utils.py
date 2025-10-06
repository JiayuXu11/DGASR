import torch
import math
import numpy as np
import torch.nn as nn
import torch.nn.functional as F 


def linear_beta_schedule(timesteps, beta_start, beta_end):
    """线性beta调度"""
    return torch.linspace(beta_start, beta_end, timesteps) # 根据timestep线性增长

def cosine_beta_schedule(timesteps, s=0.008):
    """余弦beta调度"""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1]) # 根据余弦函数计算beta alpha是beta的补数
    return torch.clip(betas, 0.0001, 0.9999) # 数值更加平稳

def extract(a, t, x_shape):
    """从a中提取对应时间步的值"""
    batch_size = t.shape[0] # 从预计算的参数序列中提取特定时间步的值
    out = a.gather(-1, t.cpu()) # 从a中提取对应时间步的值
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].
    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class DiffusionLoss(nn.Module):
    """扩散模型的损失函数"""
    def __init__(self, loss_type="l2"):
        super().__init__()
        self.loss_type = loss_type
    
    def forward(self, x_start, predicted_x):
        if self.loss_type == 'l1':
            return F.l1_loss(x_start, predicted_x)
        elif self.loss_type == 'l2':
            return F.mse_loss(x_start, predicted_x)
        elif self.loss_type == "huber":
            return F.smooth_l1_loss(x_start, predicted_x)
        else:
            raise NotImplementedError()
