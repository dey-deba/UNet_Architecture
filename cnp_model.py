import torch
import torch.nn as nn

import numpy as np

from architectures import MLP
from visualization import plot_input_channels, plot_model_x_grid, plot_model_2D_channels, plot_model_unet_output, plot_model_2D_y_out
from utils import is_shared_bandwidth, is_gm, is_gm3

def rbf_kernel(x1, x2, bandwidth):
    """ 
    Radial Basis Function (Gaussian) kernel.
    """
    return torch.exp(- (torch.cdist(x1, x2) ** 2) / (2 * bandwidth ** 2))


def compute_density_and_data(x_grid, x_context, y_context, bandwidth, epsilon, device):
    """
    Interpolate scalar data from x_context/y_context onto x_grid using RBF.
    
    Args:
        x_grid: [B, H, W, 2] - grid points
        x_context: [B, Nc, 2] - context points
        y_context: [B, Nc, 1] - context values
        bandwidth: float - bandwidth for Gaussian kernel
        epsilon: float - small value to avoid division by zero        
    Returns:
        density_grid: [B, H, W] - density values on the grid
        data_grid: [B, H, W] - interpolated values on the grid
    """
    
    B, H, W, _ = x_grid.shape

    x_grid_flat = x_grid.view(B, H * W, 2) # [B, H * W, 2]

    rbf_values = rbf_kernel(x_grid_flat, x_context, bandwidth)  # [B, H * W, Nc]
    density = torch.sum(rbf_values, dim=2, keepdim=False)  # [B, H * W]
    density_grid = density.view(B, H, W) # [B, H, W]
    
    density_normalized = rbf_values / (density.unsqueeze(-1) + epsilon) # [B, H * W, Nc] / [B, H * W, 1] = [B, H * W, Nc]
    data = torch.bmm(density_normalized, y_context) # [B, H * W, Nc] x [B, Nc, 1] = [B, H * W, 1]    
    data_grid = data.view(B, H, W) # [B, H, W]

    return density_grid, data_grid


# TODO: as this function is almost same with compute_density_and_data, later merge them
def compute_density_and_data_aux(x_grid, x_context_aux, y_context_aux, bandwidth, epsilon, device):
    """
    Interpolate 5-channel auxiliary data from x_context_aux/y_context_aux onto x_grid using RBF.

    Args:
        x_grid: [B, H, W, 2] - grid points
        x_context_aux: [B, Nc_aux, 2] - auxiliary context points (shared across 5 variables)
        y_context_aux: [B, Nc_aux, 5] - auxiliary values (5 channels)
        bandwidth: float - bandwidth for Gaussian kernel
        epsilon: float - small value to avoid division by zero        
    Returns:
        density_grid_aux: [B, H, W] - density values from auxiliary context
        data_grid_aux: [B, H, W, 5] - interpolated values, one channel per aux variable
    """
    B, H, W, _ = x_grid.shape
    _, Nc_aux, C = y_context_aux.shape  # C should be 5

    x_grid_flat = x_grid.view(B, H * W, 2)  # [B, H*W, 2]

    # RBF kernel shape: [B, H*W, Nc_aux]
    rbf_values = rbf_kernel(x_grid_flat, x_context_aux, bandwidth)  # [B, H*W, Nc_aux]

    # Density from auxiliary data
    density = torch.sum(rbf_values, dim=2)  # [B, H*W]
    density_grid_aux = density.view(B, H, W)  # [B, H, W]

    # Normalize RBF weights
    density_normalized = rbf_values / (density.unsqueeze(-1) + epsilon)  # [B, H*W, Nc_aux]

    # Interpolate each of the 5 channels in parallel
    # y_context_aux: [B, Nc_aux, 5] → bmm with density_normalized: [B, H*W, Nc_aux]
    data = torch.bmm(density_normalized, y_context_aux)  # [B, H*W, 5]

    data_grid_aux = data.view(B, H, W, C)  # [B, H, W, 5]

    return density_grid_aux, data_grid_aux



# TODO: compare it with neuralprocesses lib
class Encoder(nn.Module):
    def __init__(self, USE_AUX, encoder_bandwidth, encoder_aux_bandwidth, epsilon, is_sigmoid_on, device, is_plot_model, is_print):
        super(Encoder, self).__init__()
        self.USE_AUX = USE_AUX
        
        self.encoder_bandwidth = encoder_bandwidth # initial bandwidth
        self.encoder_aux_bandwidth = encoder_aux_bandwidth # initial aux bandwidth
        self.epsilon = epsilon
        self.is_sigmoid_on = is_sigmoid_on
        
        self.device = device
        self.is_plot_model = is_plot_model
        self.is_print = is_print

        # TODO: learn bandwidth for each data point (memory usage??)
        self.activation = nn.Sigmoid()
        self.sigma_fn = torch.exp
        self.bandwidth = nn.Parameter(np.log(self.encoder_bandwidth) * torch.ones(1), requires_grad=False) # this bandwidth is used for the density and data channels TODO: if you need it learn different bandwidths for density and data channels
        if self.USE_AUX:
            # self.bandwidth_aux = self.bandwidth # TODO: think about this, should the aux bandwidth be same or different with data and density channel bandwidths?
            self.bandwidth_aux = nn.Parameter(np.log(self.encoder_aux_bandwidth) * torch.ones(1), requires_grad=False)
            
        self.in_channels = 2 # density + data
        if self.USE_AUX: 
            self.in_aux_channels = 6 # density_aux + 5_aux_var
        self.out_channels = 32 # output channels of Encoder, input channels of UNet2D
        self.hidden_dim = 128 # hidden dimension of linear layers in Encoder
        
        #self.linear_context = nn.Linear(self.in_channels, self.out_channels) # density + data channels (2 input channels) -> (64 output channel)
        
        #if self.USE_AUX:
        #    self.linear_aux = nn.Linear(self.in_aux_channels, self.out_channels) # density_aux + 5_aux_var channels (6 input channels) -> (1 output channel)
        

    def forward(self, x_grid, x_context, y_context, x_context_aux=None, y_context_aux=None):
        """
        Args:
            x_grid: [B, H, W, 2]  - grid points
            x_context: [B, Nc, 2] - context points
            y_context: [B, Nc, 1] - context values
            x_context_aux: [B, Nc_aux, 2] - optional auxiliary variable locations, same for each aux variable
            y_context_aux: [B, Nc_aux, 5] - optional auxiliary variables
        Returns:
            y_out: [B, H, W, 8]   - transformed interpolated values on the grid (channels 2) to g out_channels (8)
        """
        
        if self.is_print:
            print(f'\t\tConvDeepSet() x_context.shape {x_context.shape}')
            print(f'\t\tConvDeepSet() y_context.shape {y_context.shape}')
            print(f'\t\tConvDeepSet() x_grid.shape {x_grid.shape}')
            if self.USE_AUX:
                print(f'\t\tConvDeepSet() x_context_aux.shape {x_context_aux.shape}')
                print(f'\t\tConvDeepSet() y_context_aux.shape {y_context_aux.shape}')
            
        density_grid, data_grid = compute_density_and_data(x_grid, x_context, y_context, bandwidth=self.sigma_fn(self.bandwidth), epsilon=self.epsilon, device=self.device) # density_grid: [B, H, W], data_grid: [B, H, W]
        #density_grid = density_grid / (density_grid.amax(dim=(1,2), keepdim=True) + 1e-8) # normalize density_grid to [0, 1]
        
        if self.USE_AUX:
            density_grid_aux, data_grid_aux = compute_density_and_data_aux(x_grid, x_context_aux, y_context_aux, bandwidth=self.sigma_fn(self.bandwidth_aux), epsilon=self.epsilon, device=self.device) # density_grid: [B, H, W], data_grid: [B, H, W, 5]
            density_grid_aux  = density_grid_aux  / (density_grid_aux.amax(dim=(1,2), keepdim=True) + 1e-8) # normalize density_grid_aux to [0, 1]
            
            if self.is_print:
                print(f'\t\tConvDeepSet() density_grid_aux.shape {density_grid_aux.shape}')
                print(f'\t\tConvDeepSet() data_grid_aux.shape {data_grid_aux.shape}')

            density_grid = torch.cat([
                density_grid.unsqueeze(-1), # density_grid: [B, W, H] -> [B, W, H, 1]
                density_grid_aux.unsqueeze(-1)], # density_grid_aux: [B, W, H] -> [B, W, H, 1]
                dim=-1) # density_grid ➜ [B, W, H, 2]
            
            data_grid = torch.cat([
                data_grid.unsqueeze(-1), # data_grid: [B, W, H] -> [B, W, H, 1]
                data_grid_aux], # data_grid_aux: [B, W, H, 5]
                dim=-1) # data_grid ➜ [B, W, H, 6]
        
        if density_grid.dim() == 3: # NOTE: used for NO_AUX case
            density_grid = density_grid.unsqueeze(-1)  # [B, W, H, 1] → safe if needed

        if data_grid.dim() == 3: # NOTE: used for NO_AUX case
            data_grid = data_grid.unsqueeze(-1)  # [B, W, H, 1] → safe if needed

        if self.is_sigmoid_on:
            density_grid = self.activation(density_grid)
            
        if self.is_print:
            print(f'\t\tConvDeepSet() density_grid.shape {density_grid.shape}')
            print(f'\t\tConvDeepSet() data_grid.shape {data_grid.shape}')
            
        y_out = torch.cat([density_grid, data_grid], dim=-1)  # y_out: [B, H, W, 2], if USE_AUX y_out: [B, H, W, 8]        
        
        if self.is_print:
            print(f'\t\tConvDeepSet() before g y_out.shape {y_out.shape}')
        
        if self.is_plot_model:
            if self.USE_AUX:
                plot_model_2D_channels(x_grid, y_out, name='g_in', bandwidth_density=self.sigma_fn(self.bandwidth).item(), bandwidth_data=self.sigma_fn(self.bandwidth).item(), bandwidth_aux=self.sigma_fn(self.bandwidth_aux).item()) # TODO: update if bandwidth is different for density and data
            else:
                plot_model_2D_channels(x_grid, y_out, name='g_in', bandwidth_density=self.sigma_fn(self.bandwidth).item(), bandwidth_data=self.sigma_fn(self.bandwidth).item()) # TODO: update if bandwidth is different for density and data
    
        if self.USE_AUX:
            y_out_context = y_out[..., [0, 2]] # density and data channels # TODO: remove hardcoding
            y_out_context_aux = y_out[..., [1,3,4,5,6,7]] # density_aux and 5 aux data channels
            
            # y_out_context = self.linear_context(y_out_context)  # [B, H, W, 1] # input is density + data channels, output is 1 channel (self.out_channels)
            # y_out_context_aux = self.linear_aux(y_out_context_aux) # [B, H, W, 1]  # input is density_aux + 5 aux data channels, output is 1 channel (self.out_channels)
            
            y_out = torch.cat([y_out_context, y_out_context_aux], dim=-1)  # [B, H, W, 2] # representation of both context and aux context, output is 2 channels (self.out_channels + self.out_channels)
        else:
            y_out = self.linear_context(y_out)  # [B, H, W, 1] # input is density + data channels, output is 1 channel (self.out_channels)
            
        
        if self.is_print:
            print(f'\t\tConvDeepSet() after g y_out.shape {y_out.shape}')
        
        if self.is_plot_model:
            plot_model_2D_channels(x_grid, y_out, name='UNet2D_in', bandwidth_density=self.sigma_fn(self.bandwidth).item(), bandwidth_data=self.sigma_fn(self.bandwidth).item()) # TODO: update if bandwidth is different for density and data
        
        return y_out # if USE_AUX: y_out: [B, H, W, 2], else y_out: [B, H, W, 1]

 

class FinalLayer(nn.Module):
    def __init__(self, in_channels, out_channels, decoder_bandwidth, epsilon, device, is_plot_model, is_print, name, bandwidth=None):
        super(FinalLayer, self).__init__()
        self.device = device
        self.is_plot_model = is_plot_model
        self.is_print = is_print
        self.name = name
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.epsilon = epsilon
        self.g = self.build_weight_model()
        
        if bandwidth is None:
            self.bandwidth = nn.Parameter(np.log(decoder_bandwidth) * torch.ones(1), requires_grad=False) # TODO: instead of torch.ones(1) use torch.ones(self.in_channels)
        else:
            self.bandwidth = bandwidth
        self.sigma_fn = torch.exp

    def build_weight_model(self):        
        model = MLP(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            hidden_dim=64,
            num_layers=6,     # total number of layers (including output)
            activation=nn.ReLU
        )
        return model


    def forward(self, x_grid, x_target, h):
        """
        Compute RBF interpolation of feature map h defined on the grid x_grid, evaluated at query points x_target.
        Args:
            x_grid:   [B, H, W, 2]  - coordinates of the grid
            x_target: [B, Nt, 2]    - query coordinates
            h:        [B, H, W, 16] - feature values at the grid points
        Returns:
            y_out:    [B, Nt, 1]    - interpolated feature values at query points (after g)
        """
        
        if self.is_print:
            print(f'\t\tFinalLayer() x_grid.shape {x_grid.shape}')
            print(f'\t\tFinalLayer() h.shape {h.shape}')
            print(f'\t\tFinalLayer() x_target.shape {x_target.shape}')

        # TODO: move this to a shared decoder to avoid duplication
        B, H, W, C = h.shape

        x_grid_flat = x_grid.view(B, H * W, 2)   # [B, H * W, 2]
        h_flat = h.view(B, H * W, C)            # [B, H * W, 16]
        
        rbf_values = rbf_kernel(x_target, x_grid_flat, self.sigma_fn(self.bandwidth)) # rbf_values: [B, Nt, H * W]
        y_out = torch.bmm(rbf_values, h_flat) / (rbf_values.sum(dim=2, keepdim=True) + self.epsilon)  # [B, Nt, 16] / [B, Nt, 1] = [B, Nt, 16]
        
        if self.is_print:
            print(f'\t\tFinalLayer() y_out.shape {y_out.shape} before g')

        if torch.isnan(y_out).any():
            print(f"\t\tFinalLayer() name {self.name} {y_out} has NaNs (before g)")
        y_out = self.g(y_out) # y_out: [B, Nt, 1]
        if torch.isnan(y_out).any():
            print(f"\t\tFinalLayer() name {self.name} {y_out} has NaNs (after g)")

        if self.is_print:
            print(f'\t\tFinalLayer() y_out.shape {y_out.shape} after g')

        if self.is_plot_model:
            plot_model_2D_y_out(x_target, y_out, name=self.name, bandwidth=self.sigma_fn(self.bandwidth).item())

        return y_out


class ConvCNP(nn.Module):
    def __init__(self, USE_AUX, MODEL_TYPE, rho, H, W, epsilon, encoder_bandwidth, encoder_aux_bandwidth, decoder_bandwidth, is_sigmoid_on, device, is_plot_model=False, is_print=False):
        super(ConvCNP, self).__init__()
        self.is_plot_model = is_plot_model
        self.is_print = is_print
        # self.activation = nn.Sigmoid()
        self.softplus_fn = nn.Softplus()
        
        self.rho = rho # rho.in_channels=8, rho.out_channels=16
        self.H = H
        self.W = W
        self.epsilon = epsilon
        self.encoder_bandwidth = encoder_bandwidth
        self.encoder_aux_bandwidth = encoder_aux_bandwidth
        self.decoder_bandwidth = decoder_bandwidth
        self.is_sigmoid_on = is_sigmoid_on
        
        self.MODEL_TYPE = MODEL_TYPE
        self.USE_AUX = USE_AUX
        
        # FinalLayer output channels
        if is_gm(self.MODEL_TYPE):
            if is_shared_bandwidth(self.MODEL_TYPE):
                print(f'GM 2 Distributions with shared bandwidth.')
                shared_bandwidth = nn.Parameter(np.log(decoder_bandwidth) * torch.ones(1), requires_grad=False)
            else:
                print(f'GM 2 Distributions with 2 bandwidths (not shared).')
                shared_bandwidth = None
            
            self.out_channels = 3 # mu, sigma, pi
            self.first_dist = FinalLayer(in_channels=self.rho.out_channels,
                                        out_channels=self.out_channels,
                                        decoder_bandwidth=self.decoder_bandwidth,
                                        epsilon=self.epsilon,
                                        device=device, 
                                        is_plot_model=is_plot_model,
                                        is_print=is_print,
                                        name='first_dist',
                                        bandwidth=shared_bandwidth)
            self.second_dist = FinalLayer(in_channels=self.rho.out_channels,
                                        out_channels=self.out_channels,
                                        decoder_bandwidth=self.decoder_bandwidth,
                                        epsilon=self.epsilon,
                                        device=device, 
                                        is_plot_model=is_plot_model,
                                        is_print=is_print,
                                        name='second_dist',
                                        bandwidth=shared_bandwidth)
        elif is_gm3(self.MODEL_TYPE):
            if is_shared_bandwidth(self.MODEL_TYPE):
                print(f'GM 3 Distributions with shared bandwidth.')
                shared_bandwidth = nn.Parameter(np.log(decoder_bandwidth) * torch.ones(1), requires_grad=False)
            else:
                shared_bandwidth = None
                print(f'GM 3 Distributions with 3 bandwidths (not shared).')
            
            self.out_channels = 3 # mu, sigma, pi
            self.first_dist = FinalLayer(in_channels=self.rho.out_channels,
                                        out_channels=self.out_channels,
                                        decoder_bandwidth=self.decoder_bandwidth,
                                        epsilon=self.epsilon,
                                        device=device, 
                                        is_plot_model=is_plot_model,
                                        is_print=is_print,
                                        name='first_dist',
                                        bandwidth=shared_bandwidth)
            self.second_dist = FinalLayer(in_channels=self.rho.out_channels,
                                        out_channels=self.out_channels,
                                        decoder_bandwidth=self.decoder_bandwidth,
                                        epsilon=self.epsilon,
                                        device=device, 
                                        is_plot_model=is_plot_model,
                                        is_print=is_print,
                                        name='second_dist',
                                        bandwidth=shared_bandwidth)
            self.third_dist = FinalLayer(in_channels=self.rho.out_channels,
                                        out_channels=self.out_channels,
                                        decoder_bandwidth=self.decoder_bandwidth,
                                        epsilon=self.epsilon,
                                        device=device, 
                                        is_plot_model=is_plot_model,
                                        is_print=is_print,
                                        name='third_dist',
                                        bandwidth=shared_bandwidth)
        else:
            print(f'Naive Model with 1 Distribution with 1 bandwidth.')
            self.out_channels = 2 # mu, sigma
            self.first_dist = FinalLayer(in_channels=self.rho.out_channels,
                                        out_channels=self.out_channels,
                                        decoder_bandwidth=self.decoder_bandwidth,
                                        epsilon=self.epsilon,
                                        device=device, 
                                        is_plot_model=is_plot_model,
                                        is_print=is_print,
                                        name='first_dist')
        
        self.encoder = Encoder(USE_AUX=self.USE_AUX,
                                encoder_bandwidth=self.encoder_bandwidth,
                                encoder_aux_bandwidth=self.encoder_aux_bandwidth,
                                epsilon=self.epsilon,
                                is_sigmoid_on=self.is_sigmoid_on,
                                device=device, 
                                is_plot_model=is_plot_model,
                                is_print=is_print)
        
        self.device = device

   

    def forward(self, x_context, y_context, x_target, x_context_aux=None, y_context_aux=None):
        '''
        Args:
            x_context: [B, Nc, 2]
            y_context: [B, Nc, 1]
            x_target: [B, Nt, 2] # Nt=19938 points
            x_context_aux: [B, Nc_aux, 2] - optional auxiliary variable locations, same for each aux variable
            y_context_aux: [B, Nc_aux, 5] - optional auxiliary variables
        Returns:
            mean: [B, Nt, 1]
            sigma: [B, Nt, 1]
        '''
        if self.is_print:
            print(f'\n')
            print(f'\tConvCNP() x_context.shape {x_context.shape}')
            print(f'\tConvCNP() y_context.shape {y_context.shape}')
            print(f'\tConvCNP() x_target.shape {x_target.shape}')
            if self.USE_AUX:
                print(f'\t\tConvDeepSet() x_context_aux.shape {x_context_aux.shape}')
                print(f'\t\tConvDeepSet() y_context_aux.shape {y_context_aux.shape}')
        
        if self.is_plot_model:
            plot_input_channels(x_context, y_context, x_context_aux, y_context_aux)
            
        # TODO: plot input. y_context and y_context_aux
        B = x_context.shape[0]
        margin = 0.1  # or any value you want
        
        x_min = torch.amin(x_target, dim=(0, 1)) - margin # min across batch_size and Nt points # TODO: why cpu()?
        x_max = torch.amax(x_target, dim=(0, 1)) +  margin # max across batch_size and Nt points
        
        x_min = x_min.cpu().numpy() if isinstance(x_min, torch.Tensor) else x_min
        x_max = x_max.cpu().numpy() if isinstance(x_max, torch.Tensor) else x_max
        
        # longitude resolution
        H = self.H #int(to_multiple(self.points_per_unit * (x_max[0] - x_min[0]), self.multiplier))
        x0_grid = torch.linspace(x_min[0], x_max[0], H).to(self.device) # end inclusive
        
        # latitude resolution
        W = self.W # int(to_multiple(self.points_per_unit * (x_max[1] - x_min[1]), self.multiplier))
        x1_grid = torch.linspace(x_min[1], x_max[1], W).to(self.device) # end inclusive
        
        X0, X1 = torch.meshgrid(x0_grid, x1_grid, indexing='ij')
        x_grid = torch.stack((X0, X1), dim=-1)  # x_grid:[H, W, 2]
        x_grid = x_grid.unsqueeze(0).repeat(B, 1, 1, 1) # x_grid:[B, H, W, 2]
        
        if self.is_print:
            print(f'\tConvCNP() x_grid.shape {x_grid.shape}')
        
        if self.is_plot_model:
            plot_model_x_grid(x_grid, x_context, y_context) # plot x_context, y_context on x_grid
        
        if self.USE_AUX:
            h = self.encoder(x_grid, x_context, y_context, x_context_aux, y_context_aux) # h:[B, H, W, 2]
        else:
            h = self.encoder(x_grid, x_context, y_context) # h:[B, H, W, 1]
        
        if self.is_print:
            print(f'\tConvCNP() before rho h.shape {h.shape}')
            
        h = self.rho(h) # input: h:[B, H, W, 2] or [B, H, W, 1], output: h:[B, H, W, 16]
        if self.is_print:
            print(f'\tConvCNP() after rho h.shape {h.shape}')
        
        if self.is_plot_model:
            plot_model_unet_output(x_grid, h, name='UNet2D_out')
            
        if self.is_print:
            print(f'\n')

        
        # TODO: make it generic
        if is_gm(self.MODEL_TYPE):
            first_dist = self.first_dist(x_grid, x_target, h) # TODO: unify the representation first? than compute the mean and sigma?
            second_dist = self.second_dist(x_grid, x_target, h)
            
            mu1, sigma1, logit_pi1 = first_dist[:, :, 0].unsqueeze(-1), first_dist[:, :, 1].unsqueeze(-1), first_dist[:, :, 2].unsqueeze(-1)
            mu2, sigma2, logit_pi2 = second_dist[:, :, 0].unsqueeze(-1), second_dist[:, :, 1].unsqueeze(-1), second_dist[:, :, 2].unsqueeze(-1)
            
            sigma1 = torch.clamp(self.softplus_fn(sigma1), min=1e-3, max=10.0) # for normalized data
            sigma2 = torch.clamp(self.softplus_fn(sigma2), min=1e-3, max=10.0) # for normalized data
            
            logits = torch.cat([logit_pi1, logit_pi2], dim=-1)  # [B, Nt, 2]
            log_pi = torch.log_softmax(logits, dim=-1)  # [B, Nt, 2]
            log_pi1 = log_pi[..., 0:1] # [B, Nt, 1]
            log_pi2 = log_pi[..., 1:2] # [B, Nt, 1]

            return mu1, sigma1, log_pi1, mu2, sigma2, log_pi2
        elif is_gm3(self.MODEL_TYPE):
            first_dist = self.first_dist(x_grid, x_target, h)
            second_dist = self.second_dist(x_grid, x_target, h)
            third_dist = self.third_dist(x_grid, x_target, h)
            
            mu1, sigma1, logit_pi1 = first_dist[:, :, 0].unsqueeze(-1), first_dist[:, :, 1].unsqueeze(-1), first_dist[:, :, 2].unsqueeze(-1)
            mu2, sigma2, logit_pi2 = second_dist[:, :, 0].unsqueeze(-1), second_dist[:, :, 1].unsqueeze(-1), second_dist[:, :, 2].unsqueeze(-1)
            mu3, sigma3, logit_pi3 = third_dist[:, :, 0].unsqueeze(-1), third_dist[:, :, 1].unsqueeze(-1), third_dist[:, :, 2].unsqueeze(-1)
            
            sigma1 = self.softplus_fn(sigma1) + 1e-6  # prevent exact zero
            sigma2 = self.softplus_fn(sigma2) + 1e-6  # prevent exact zero
            sigma3 = self.softplus_fn(sigma3) + 1e-6  # prevent exact zero
            
            logits = torch.cat([logit_pi1, logit_pi2, logit_pi3], dim=-1)  # [B, Nt, 3]
            log_pi = torch.log_softmax(logits, dim=-1)  # [B, Nt, 3]
            log_pi1 = log_pi[..., 0:1] # [B, Nt, 1]
            log_pi2 = log_pi[..., 1:2] # [B, Nt, 1]
            log_pi3 = log_pi[..., 2:3] # [B, Nt, 1]

            return mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, mu3, sigma3, log_pi3
        else:
            first_dist = self.first_dist(x_grid, x_target, h)
            
            mu, sigma = first_dist[:, :, 0].unsqueeze(-1), first_dist[:, :, 1].unsqueeze(-1)
            
            sigma = torch.clamp(self.softplus_fn(sigma), min=1e-3, max=10.0) # for normalized data
            # sigma = self.softplus_fn(sigma) + 1e-6  # prevent exact zero
        
            return mu, sigma

    @property
    def num_params(self):
        """Number of parameters in model."""
        return np.sum([torch.tensor(param.shape).prod()
                       for param in self.parameters()])