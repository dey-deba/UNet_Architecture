import torch
torch.autograd.set_detect_anomaly(True)
import numpy as np
import os
from tqdm import tqdm
import sys

from architectures import UNet2D
from cnp_model import ConvCNP
from utils import np_rng, gaussian_logpdf, mixture_loss, mixture_loss_3dist, is_gm, is_gm3
from visualization import plot_loss
from eval import eval_model_and_plot
from common import compute_validation_rmse, compute_NLL


def create_model(USE_AUX, MODEL_TYPE, H, W, epsilon, encoder_bandwidth, encoder_aux_bandwidth, decoder_bandwidth, is_sigmoid_on, device, load_init_model_unique_id, rho=UNet2D()):
    model = ConvCNP(USE_AUX, MODEL_TYPE, rho=rho, H=H, W=W, epsilon=epsilon, encoder_bandwidth=encoder_bandwidth, encoder_aux_bandwidth=encoder_aux_bandwidth, decoder_bandwidth=decoder_bandwidth, is_sigmoid_on=is_sigmoid_on, device=device)
    model.to(device)
    return model


# TODO: use indices instead of copying the data?
# TODO: use batch_size later? but how to stack different Ncs such that torch.Size([1, 391, 2]) and torch.Size([1, 463, 2]), later change task in y_mean, y_std = model(task['X_c'], task['Y_c'], task['X_t']) to batch if needed
def run_epoch(USE_AUX, MODEL_TYPE, train_tasks, model, optimizer, device, batch_size=1):
    num_train_tasks = len(train_tasks)
    task_indices = np.arange(num_train_tasks)
    np_rng.shuffle(task_indices) # randomize training task indices, in place
    
    # print(f'task_indices {task_indices}')
    reduction = 'batched_mean'
    batch_loss = []
    for task_idx in task_indices:
        task = train_tasks[task_idx]
        
        '''
        X_c = task['X_c'] # ([batch_size, Nc, 2])
        Y_c = task['Y_c'] # ([batch_size, Nc, 1])
        X_t = task['X_t'] # ([batch_size, Nt, 2])
        Y_t = task['Y_t'] # ([batch_size, Nt, 1])
        
        print(f'\ttask_idx {task_idx}')
        
        print(f'\t\tX_c.shape {X_c.shape}')
        print(f'\t\tY_c.shape {Y_c.shape}')
        print(f'\t\tX_t.shape {X_t.shape}')
        print(f'\t\tY_t.shape {Y_t.shape}')
        '''

        if is_gm(MODEL_TYPE):
            if USE_AUX:
                mu1, sigma1, log_pi1, mu2, sigma2, log_pi2 = model(task['X_c'], task['Y_c'], task['X_t'], task['X_c_aux'], task['Y_c_aux'])
            else:
                mu1, sigma1, log_pi1, mu2, sigma2, log_pi2 = model(task['X_c'], task['Y_c'], task['X_t'])
            obj = mixture_loss(task['Y_t'], mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, reduction=reduction)
        elif is_gm3(MODEL_TYPE):
            if USE_AUX:
                mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, mu3, sigma3, log_pi3 = model(task['X_c'], task['Y_c'], task['X_t'], task['X_c_aux'], task['Y_c_aux'])
            else:
                mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, mu3, sigma3, log_pi3 = model(task['X_c'], task['Y_c'], task['X_t'])
            obj = mixture_loss_3dist(task['Y_t'], mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, mu3, sigma3, log_pi3, reduction=reduction)
        else:
            if USE_AUX:
                y_mean, y_std = model(task['X_c'], task['Y_c'], task['X_t'], task['X_c_aux'], task['Y_c_aux'])
            else:
                y_mean, y_std = model(task['X_c'], task['Y_c'], task['X_t'])
            obj = -gaussian_logpdf(task['Y_t'], y_mean, y_std, reduction=reduction)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
        
        batch_loss.append(obj.item()) # TODO: debug: why NLL is too high values?
    
    epoch_loss = np.array(batch_loss).mean()
    return epoch_loss


def train_model(experiment_folder, USE_AUX, MODEL_TYPE, train_tasks, validation_tasks, test_tasks, num_epochs, lr, H, W, epsilon, encoder_bandwidth, encoder_aux_bandwidth, decoder_bandwidth, is_sigmoid_on, device, load_init_model_unique_id):
    PLOT_EACH = 10
    PRINT_LOSS_EACH = 100
    model = create_model(USE_AUX, MODEL_TYPE, H, W, epsilon, encoder_bandwidth, encoder_aux_bandwidth, decoder_bandwidth, is_sigmoid_on, device, load_init_model_unique_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    validation_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, validation_tasks)
    print(f'Validation NLL of the initialized model {validation_NLL}')
    
    model.train()
    losses, validation_NLLs, validation_NLL_best = [], [], np.inf
    for epoch in tqdm(range(1, num_epochs+1)):
        epoch_loss = run_epoch(USE_AUX, MODEL_TYPE, train_tasks, model, optimizer, device)
        losses.append(epoch_loss)
        
        validation_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, validation_tasks)
        validation_NLLs.append(validation_NLL)
        
        if epoch % PLOT_EACH == 0:
            print(f'Epoch {epoch} NLL {epoch_loss} Validation NLL {validation_NLL}')
            plot_loss(experiment_folder, USE_AUX, MODEL_TYPE, losses, validation_NLLs)
            sys.stdout.flush() # flush to stdout
        
        if validation_NLLs[-1] < validation_NLL_best:
            validation_NLL_best = validation_NLLs[-1]
            print(f'Best validation NLL is updated! {validation_NLL_best}') # {validation_rmse_best:.2f}
            save_model(experiment_folder, USE_AUX, MODEL_TYPE, epoch, model)
            eval_model_and_plot(experiment_folder, USE_AUX, MODEL_TYPE, model, test_tasks) # NOTE: not necessary but i still test the model during training
            print()
            sys.stdout.flush() # flush to stdout
    
        if epoch % PRINT_LOSS_EACH == 0:
            print(f'Best validation NLL {validation_NLL_best}')
            print(f'validation_NLLs {validation_NLLs}')
            print(f'losses {losses}')
            sys.stdout.flush() # flush to stdout



def save_model(experiment_folder, USE_AUX, MODEL_TYPE, epoch, model):
    if USE_AUX:
        model_name = f"aux{MODEL_TYPE}model.pt"
    else:
        model_name = f"{MODEL_TYPE}model.pt"
    model_path = os.path.join(experiment_folder, model_name)
    
    torch.save(model.state_dict(), model_path)
    # print(f'{MODEL_TYPE}model epoch={epoch} is saved.')