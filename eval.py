import torch

import sys
import numpy as np
from datetime import datetime, timedelta

from architectures import UNet2D
from cnp_model import ConvCNP
from visualization import plot_for_paper_geopandas, plot_for_paper, plot_map, plot_gaussian_mixture, plot_gaussian_mixture_3dist, plot_Nc_vs_RMSE, plot_map_sensor, plot_map_uncertainties
from utils import to_numpy, is_gm, is_gm3
from data import unnormalize_lon_lat, unnormalize_thetao, generate_tasks
from common import predict_model, compute_validation_rmse, compute_NLL, compute_validation_rmse_single_dist, compute_NLL_single_dist, get_NLL_values, get_NLL_values_single_dist


def load_model(experiment_folder, USE_AUX, MODEL_TYPE, device, model_name, H, W, epsilon, encoder_bandwidth, encoder_aux_bandwidth, decoder_bandwidth, is_sigmoid_on, rho=UNet2D()):
    model = ConvCNP(USE_AUX, MODEL_TYPE, rho=rho, H=H, W=W, epsilon=epsilon, encoder_bandwidth=encoder_bandwidth, encoder_aux_bandwidth=encoder_aux_bandwidth, decoder_bandwidth=decoder_bandwidth, is_sigmoid_on=is_sigmoid_on, device=device) # TODO: also save the model architecture and hyperparameters
    model.load_state_dict(torch.load(f'{experiment_folder}/{model_name}', weights_only=True))
    model.eval()
    model.to(device)
    print(f'model {model_name} is loaded.')
    
    return model

# TODO: save values into a file
def compute_and_plot_Nc_vs_RMSE(USE_AUX, MODEL_TYPE, model, norm_baltic_sea_dataset, aux_context_set, device):
    ALL_TEST_RANGE = ("2022-01-01", "2023-12-31")
    start_date = datetime.strptime(ALL_TEST_RANGE[0], "%Y-%m-%d")
    end_date = datetime.strptime(ALL_TEST_RANGE[1], "%Y-%m-%d")
    DAY_INTERVAL = 10 # 730/10=73 days = D
    N = 20 # randomly average N tasks for the same Nc
    
    THRESHOLD_LEV = 6
    coast_indices = np.load(f'coast_info/coast_indices_THRESHOLD_LEV={THRESHOLD_LEV}.npy', )
    print(f'coast_indices {coast_indices}')
    
    num_test_task = 1
    NC_LIST_TEST = list(range(0, 11, 1)) # + list(range(60, 501, 10)) + list(range(600, 1_501, 100)) + list(range(1600, 19_938, 1_000)) + list([19_938])
    
    for NC in NC_LIST_TEST:
        nc_test_range = (NC, NC+1)
        current_date = start_date
        Nc_rmse_list = [] # each Nc has D days * N randomized = D*N tasks
        Nc_NLL_list = []
        Nc_local_rmse_list = []
        Nc_local_NLL_list = []
        while current_date < end_date:
            next_date = current_date
            if next_date < end_date:
                test_range = (current_date.strftime("%Y-%m-%d"), next_date.strftime("%Y-%m-%d"))
                for i in range(N):
                    # np_rng = np.random.default_rng(seed=i+1)
                    test_tasks = generate_tasks(USE_AUX, norm_baltic_sea_dataset, aux_context_set, test_range, num_test_task, nc_test_range, device=device) # TODO: you can update generate_tasks to generate tasks more elegantly
                    rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks)  # currently num_test_task = 1 so test_tasks have only 1 task, there mean_rmse is the same as rmse
                    NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks)
                    local_rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks, coast_indices)
                    local_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks, coast_indices)
                    Nc_rmse_list.append(rmse)
                    Nc_NLL_list.append(NLL)
                    Nc_local_rmse_list.append(local_rmse)
                    Nc_local_NLL_list.append(local_NLL)
            current_date = current_date + timedelta(days=DAY_INTERVAL)
        print(f'Nc = {NC} Nc_rmse_list {Nc_rmse_list}')
        print(f'Nc = {NC} Nc_NLL_list {Nc_NLL_list}')
        print(f'Nc = {NC} Nc_local_rmse_list {Nc_local_rmse_list}')
        print(f'Nc = {NC} Nc_local_NLL_list {Nc_local_NLL_list}')
        print(f'RMSE for Nc = {NC} mean {np.mean(Nc_rmse_list)} std {np.std(Nc_rmse_list)}') # mean and std over D*N tasks for each Nc
        print(f'NLL for Nc = {NC} mean {np.mean(Nc_NLL_list)} std {np.std(Nc_NLL_list)}') # mean and std over D*N tasks for each Nc
        print(f'Local RMSE for Nc = {NC} mean {np.mean(Nc_local_rmse_list)} std {np.std(Nc_local_rmse_list)}') # mean and std over D*N tasks for each Nc
        print(f'Local NLL for Nc = {NC} mean {np.mean(Nc_local_NLL_list)} std {np.std(Nc_local_NLL_list)}') # mean and std over D*N tasks for each Nc
        sys.stdout.flush() # flush to stdout
    
    # mean_rmse_list, std_rmse_list = np.array(mean_rmse_list), np.array(std_rmse_list)
    # plot_Nc_vs_RMSE(MODEL_TYPE, NC_LIST_TEST, mean_rmse_list, std_rmse_list, text=f'DATE={ALL_TEST_RANGE[0]}_{ALL_TEST_RANGE[1]} DAY_INTERVAL={DAY_INTERVAL} N={N}')


def eval_model_and_plot(experiment_folder, USE_AUX, MODEL_TYPE, model, test_tasks):
    for test_task in test_tasks:
        # print_task(test_task)
        
        date = test_task['date']
        
        if is_gm(MODEL_TYPE):
            y_pred_mean, y_pred_std, mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, _, _, _ = predict_model(USE_AUX, MODEL_TYPE, model, test_task)
            pi1 = torch.exp(log_pi1)
            pi2 = torch.exp(log_pi2)
        elif is_gm3(MODEL_TYPE):
            y_pred_mean, y_pred_std, mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, mu3, sigma3, log_pi3 = predict_model(USE_AUX, MODEL_TYPE, model, test_task)
            pi1 = torch.exp(log_pi1)
            pi2 = torch.exp(log_pi2)
            pi3 = torch.exp(log_pi3)
        else:
            y_pred_mean, y_pred_std, _, _, _, _, _, _, _, _, _ = predict_model(USE_AUX, MODEL_TYPE, model, test_task)
            
        y_ground_truth = test_task['Y_t']
        y_context = test_task['Y_c']
        
        x_target = test_task['X_t']
        x_context = test_task['X_c']
        
        # only plot first index (first instance of the batch)
        IDX = 0
        
        x_target_np = to_numpy(x_target[IDX]) # convert from X_t torch.Size([1, 19938, 2]) torch.float32 to np (19938, 2)
        longitudes, latitudes = unnormalize_lon_lat(x_target_np[:, 0], x_target_np[:, 1]) # lon and lat respectively
        x_target_np = np.column_stack((longitudes, latitudes))
        
        x_context_np = to_numpy(x_context[IDX]) # convert from X_c torch.Size([1, Nc, 2]) torch.float32 to np (Nc, 2)
        longitudes, latitudes = unnormalize_lon_lat(x_context_np[:, 0], x_context_np[:, 1]) # lon and lat respectively
        x_context_np = np.column_stack((longitudes, latitudes))
        
        y_ground_truth_np = unnormalize_thetao(to_numpy(y_ground_truth[IDX])) # convert from Y_t torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1)
        y_pred_mean_np = unnormalize_thetao(to_numpy(y_pred_mean[IDX])) # convert from Y_pred_mean torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1)
        y_pred_std_np = unnormalize_thetao(to_numpy(y_pred_std[IDX])) # convert from Y_pred_mean torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1) # TODO: what does it mean to unnormalize std?
        
        y_context_np = unnormalize_thetao(to_numpy(y_context[IDX])) # NOTE: this is not used in plot_map for now
        
        N_c = test_task['X_c'].shape[1]
        
        # TODO: you can do this in the main, and avoid rereading from file
        THRESHOLD_LEV = 6
        coast_indices = np.load(f'coast_info/coast_indices_THRESHOLD_LEV={THRESHOLD_LEV}.npy', ) # Ncoast = 1739
        # print(f'coast_indices {coast_indices}')
        all_indices = np.arange(y_ground_truth_np.shape[0])  # Ntarget_all = 19938
        offshore_indices = np.setdiff1d(all_indices, coast_indices) # Noffshore = 18199
        # print(f'Ncoast={coast_indices.shape[0]} Noffshore={offshore_indices.shape[0]} Ntarget_all={all_indices.shape[0]}')

        # eval metrics
        rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks)  # currently num_test_task = 1 so test_tasks have only 1 task, there mean_rmse is the same as rmse
        avg_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks) / x_target_np.shape[0] # divide it by Nt=19938
        coast_rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks, coast_indices)
        coast_avg_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks, coast_indices) / coast_indices.shape[0] # divide it by Nshallow=1739
        offshore_rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks, offshore_indices)
        offshore_avg_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks, offshore_indices) / offshore_indices.shape[0] # divide it by Noffshore=18199
        
        print("rmse - ",rmse)
        print("NLL - ",avg_NLL)
        print("N_c -",N_c)

        NLL_values = get_NLL_values(USE_AUX, MODEL_TYPE, model, test_tasks[0]) # (B, Nt, 1)
        NLL_values = to_numpy(NLL_values[IDX]) # convert from torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1)
        
        # TODO: similar to difference plot, you can also plot the NLL at each target location (log(sigma^2) + ((y-mu)^2/sigma^2))
        #plot_map(experiment_folder, USE_AUX, MODEL_TYPE, date, N_c, x_target_np, y_ground_truth_np, y_pred_mean_np, y_pred_std_np, x_context_np, y_context_np, NLL_values, rmse, avg_NLL, coast_rmse, coast_avg_NLL, offshore_rmse, offshore_avg_NLL)
        
        if is_gm(MODEL_TYPE):
            
            mu1_np = unnormalize_thetao(to_numpy(mu1[IDX]))
            sigma1_np = unnormalize_thetao(to_numpy(sigma1[IDX]))
            pi1_np = to_numpy(pi1[IDX])
            
            mu2_np = unnormalize_thetao(to_numpy(mu2[IDX]))
            sigma2_np = unnormalize_thetao(to_numpy(sigma2[IDX]))
            pi2_np = to_numpy(pi2[IDX])
            
            # Aleatoric variance (within-component)
            # formula: alpha*sigma1^2 + (1-alpha)*sigma2^2
            aleatoric_uncertainty = pi1_np * sigma1_np**2 + pi2_np * sigma2_np**2

            # Epistemic variance (between-component)
            # formula: alpha*(1-alpha)*(mu1 - mu2)^2
            epistemic_uncertainty = pi1_np * pi2_np * (mu1_np - mu2_np)**2
    
            
            # TODO: plot epistemic and aleatoric uncertainty from each mixture component
            #plot_map_uncertainties(epistemic_uncertainty, aleatoric_uncertainty, experiment_folder, USE_AUX, MODEL_TYPE, date, N_c, x_target_np, y_ground_truth_np, y_pred_mean_np, y_pred_std_np, x_context_np, y_context_np, NLL_values, rmse, avg_NLL, coast_rmse, coast_avg_NLL, offshore_rmse, offshore_avg_NLL)
        
            
            # eval metrics
            dist1_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1)  # currently num_test_task = 1 so test_tasks have only 1 task, there mean_rmse is the same as rmse
            dist1_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1) / x_target_np.shape[0] # divide it by Nt=19938
            dist1_coast_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1, coast_or_offshore_indices=coast_indices)
            dist1_coast_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1, coast_or_offshore_indices=coast_indices) / coast_indices.shape[0] # divide it by Nshallow=1739
            dist1_offshore_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1, coast_or_offshore_indices=offshore_indices)
            dist1_offshore_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1, coast_or_offshore_indices=offshore_indices) / offshore_indices.shape[0] # divide it by Noffshore=18199
            dist1_NLL_values = get_NLL_values_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks[0], dist_id=1)
            dist1_NLL_values = to_numpy(dist1_NLL_values[IDX])
            
            dist2_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2)  # currently num_test_task = 1 so test_tasks have only 1 task, there mean_rmse is the same as rmse
            dist2_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2) / x_target_np.shape[0] # divide it by Nt=19938
            dist2_coast_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2, coast_or_offshore_indices=coast_indices)
            dist2_coast_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2, coast_or_offshore_indices=coast_indices) / coast_indices.shape[0] # divide it by Nshallow=1739
            dist2_offshore_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2, coast_or_offshore_indices=offshore_indices)
            dist2_offshore_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2, coast_or_offshore_indices=offshore_indices) / offshore_indices.shape[0] # divide it by Noffshore=18199
            dist2_NLL_values = get_NLL_values_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks[0], dist_id=2)
            dist2_NLL_values = to_numpy(dist2_NLL_values[IDX])
            
            #plot_gaussian_mixture(experiment_folder, USE_AUX, MODEL_TYPE, date, N_c, x_target_np, y_ground_truth_np, mu1_np, sigma1_np, mu2_np, sigma2_np, pi1_np, pi2_np, x_context_np, y_context_np, dist1_rmse, dist1_coast_rmse, dist1_offshore_rmse, dist2_rmse, dist2_coast_rmse, dist2_offshore_rmse, dist1_avg_NLL, dist1_coast_avg_NLL, dist1_offshore_avg_NLL, dist2_avg_NLL, dist2_coast_avg_NLL, dist2_offshore_avg_NLL, dist1_NLL_values, dist2_NLL_values)
        elif is_gm3(MODEL_TYPE):
            mu1_np = unnormalize_thetao(to_numpy(mu1[IDX]))
            sigma1_np = unnormalize_thetao(to_numpy(sigma1[IDX]))
            pi1_np = to_numpy(pi1[IDX])
            
            mu2_np = unnormalize_thetao(to_numpy(mu2[IDX]))
            sigma2_np = unnormalize_thetao(to_numpy(sigma2[IDX]))
            pi2_np = to_numpy(pi2[IDX])
            
            mu3_np = unnormalize_thetao(to_numpy(mu3[IDX]))
            sigma3_np = unnormalize_thetao(to_numpy(sigma3[IDX]))
            pi3_np = to_numpy(pi3[IDX])
            
            #plot_gaussian_mixture_3dist(experiment_folder, USE_AUX, MODEL_TYPE, date, N_c, x_target_np, y_ground_truth_np, mu1_np, sigma1_np, mu2_np, sigma2_np, mu3_np, sigma3_np, pi1_np, pi2_np, pi3_np, x_context_np, y_context_np)
            

# TODO: update this coast and offshore rmse and NLL
def eval_model_and_plot_sensor_placement(ACQ_FNC, experiment_folder, USE_AUX, MODEL_TYPE, model, test_tasks, acquisition_values):
    for test_task in test_tasks:
        # print_task(test_task)
        
        date = test_task['date']
        
        if is_gm(MODEL_TYPE):
            y_pred_mean, y_pred_std, mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, _, _, _ = predict_model(USE_AUX, MODEL_TYPE, model, test_task)
            pi1 = torch.exp(log_pi1)
            pi2 = torch.exp(log_pi2)
        elif is_gm3(MODEL_TYPE):
            y_pred_mean, y_pred_std, mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, mu3, sigma3, log_pi3 = predict_model(USE_AUX, MODEL_TYPE, model, test_task)
            pi1 = torch.exp(log_pi1)
            pi2 = torch.exp(log_pi2)
            pi3 = torch.exp(log_pi3)
        else:
            y_pred_mean, y_pred_std, _, _, _, _, _, _, _, _, _ = predict_model(USE_AUX, MODEL_TYPE, model, test_task)
            
        y_ground_truth = test_task['Y_t']
        y_context = test_task['Y_c']
        
        x_target = test_task['X_t']
        x_context = test_task['X_c']
        
        # only plot first index (first instance of the batch)
        IDX = 0
        
        x_target_np = to_numpy(x_target[IDX]) # convert from X_t torch.Size([1, 19938, 2]) torch.float32 to np (19938, 2)
        longitudes, latitudes = unnormalize_lon_lat(x_target_np[:, 0], x_target_np[:, 1]) # lon and lat respectively
        x_target_np = np.column_stack((longitudes, latitudes))
        
        x_context_np = to_numpy(x_context[IDX]) # convert from X_c torch.Size([1, Nc, 2]) torch.float32 to np (Nc, 2)
        longitudes, latitudes = unnormalize_lon_lat(x_context_np[:, 0], x_context_np[:, 1]) # lon and lat respectively
        x_context_np = np.column_stack((longitudes, latitudes))
        
        y_ground_truth_np = unnormalize_thetao(to_numpy(y_ground_truth[IDX])) # convert from Y_t torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1)
        y_pred_mean_np = unnormalize_thetao(to_numpy(y_pred_mean[IDX])) # convert from Y_pred_mean torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1)
        y_pred_std_np = unnormalize_thetao(to_numpy(y_pred_std[IDX])) # convert from Y_pred_mean torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1) # TODO: what does it mean to unnormalize std?
        
        y_context_np = unnormalize_thetao(to_numpy(y_context[IDX])) # NOTE: this is not used in plot_map for now
        
        N_c = test_task['X_c'].shape[1]
        
        # TODO: you can do this in the main, and avoid rereading from file
        THRESHOLD_LEV = 6
        coast_indices = np.load(f'coast_info/coast_indices_THRESHOLD_LEV={THRESHOLD_LEV}.npy', )
        # print(f'coast_indices {coast_indices}')
        all_indices = np.arange(y_ground_truth_np.shape[0])  # Ntarget_all = 19938
        offshore_indices = np.setdiff1d(all_indices, coast_indices) # Noffshore = 18199
        # print(f'Ncoast={coast_indices.shape[0]} Noffshore={offshore_indices.shape[0]} Ntarget_all={all_indices.shape[0]}')
        
        # eval metrics
        rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks)  # currently num_test_task = 1 so test_tasks have only 1 task, there mean_rmse is the same as rmse
        avg_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks) / x_target_np.shape[0] # divide it by Nt=19938
        coast_rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks, coast_indices)
        coast_avg_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks, coast_indices) / coast_indices.shape[0] # divide it by Nshallow=1739
        offshore_rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks, offshore_indices)
        offshore_avg_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks, offshore_indices) / offshore_indices.shape[0] # divide it by Noffshore=18199

        # TODO: add all eval metrics to here as in plot_map
        plot_map_sensor(experiment_folder, USE_AUX, MODEL_TYPE, date, N_c, x_target_np, y_ground_truth_np, y_pred_mean_np, y_pred_std_np, acquisition_values, x_context_np, y_context_np, rmse, avg_NLL, coast_rmse, coast_avg_NLL, offshore_rmse, offshore_avg_NLL, ACQ_FNC=ACQ_FNC)
        
        if is_gm(MODEL_TYPE):
            mu1_np = unnormalize_thetao(to_numpy(mu1[IDX]))
            sigma1_np = unnormalize_thetao(to_numpy(sigma1[IDX]))
            pi1_np = to_numpy(pi1[IDX])
            
            mu2_np = unnormalize_thetao(to_numpy(mu2[IDX]))
            sigma2_np = unnormalize_thetao(to_numpy(sigma2[IDX]))
            pi2_np = to_numpy(pi2[IDX])
            
            # Aleatoric variance (within-component)
            # formula: alpha*sigma1^2 + (1-alpha)*sigma2^2
            aleatoric_uncertainty = pi1_np * sigma1_np**2 + pi2_np * sigma2_np**2

            # Epistemic variance (between-component)
            # formula: alpha*(1-alpha)*(mu1 - mu2)^2
            epistemic_uncertainty = pi1_np * pi2_np * (mu1_np - mu2_np)**2
    
            NLL_values = get_NLL_values(USE_AUX, MODEL_TYPE, model, test_tasks[0]) # (B, Nt, 1)
            NLL_values = to_numpy(NLL_values[IDX]) # convert from torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1)
        
            # TODO: plot epistemic and aleatoric uncertainty from each mixture component
            plot_map_uncertainties(epistemic_uncertainty, aleatoric_uncertainty, experiment_folder, USE_AUX, MODEL_TYPE, date, N_c, x_target_np, y_ground_truth_np, y_pred_mean_np, y_pred_std_np, x_context_np, y_context_np, NLL_values, rmse, avg_NLL, coast_rmse, coast_avg_NLL, offshore_rmse, offshore_avg_NLL, ACQ_FNC=ACQ_FNC)
            
            # eval metrics
            dist1_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1)  # currently num_test_task = 1 so test_tasks have only 1 task, there mean_rmse is the same as rmse
            dist1_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1) / x_target_np.shape[0] # divide it by Nt=19938
            dist1_coast_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1, coast_or_offshore_indices=coast_indices)
            dist1_coast_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1, coast_or_offshore_indices=coast_indices) / coast_indices.shape[0] # divide it by Nshallow=1739
            dist1_offshore_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1, coast_or_offshore_indices=offshore_indices)
            dist1_offshore_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=1, coast_or_offshore_indices=offshore_indices) / offshore_indices.shape[0] # divide it by Noffshore=18199
            dist1_NLL_values = get_NLL_values_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks[0], dist_id=1)
            dist1_NLL_values = to_numpy(dist1_NLL_values[IDX])
            
            dist2_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2)  # currently num_test_task = 1 so test_tasks have only 1 task, there mean_rmse is the same as rmse
            dist2_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2) / x_target_np.shape[0] # divide it by Nt=19938
            dist2_coast_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2, coast_or_offshore_indices=coast_indices)
            dist2_coast_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2, coast_or_offshore_indices=coast_indices) / coast_indices.shape[0] # divide it by Nshallow=1739
            dist2_offshore_rmse = compute_validation_rmse_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2, coast_or_offshore_indices=offshore_indices)
            dist2_offshore_avg_NLL = compute_NLL_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks, dist_id=2, coast_or_offshore_indices=offshore_indices) / offshore_indices.shape[0] # divide it by Noffshore=18199
            dist2_NLL_values = get_NLL_values_single_dist(USE_AUX, MODEL_TYPE, model, test_tasks[0], dist_id=2)
            dist2_NLL_values = to_numpy(dist2_NLL_values[IDX])
            
            plot_gaussian_mixture(experiment_folder, USE_AUX, MODEL_TYPE, date, N_c, x_target_np, y_ground_truth_np, mu1_np, sigma1_np, mu2_np, sigma2_np, pi1_np, pi2_np, x_context_np, y_context_np, dist1_rmse, dist1_coast_rmse, dist1_offshore_rmse, dist2_rmse, dist2_coast_rmse, dist2_offshore_rmse, dist1_avg_NLL, dist1_coast_avg_NLL, dist1_offshore_avg_NLL, dist2_avg_NLL, dist2_coast_avg_NLL, dist2_offshore_avg_NLL, dist1_NLL_values, dist2_NLL_values, ACQ_FNC=ACQ_FNC)
        elif is_gm3(MODEL_TYPE):
            mu1_np = unnormalize_thetao(to_numpy(mu1[IDX]))
            sigma1_np = unnormalize_thetao(to_numpy(sigma1[IDX]))
            pi1_np = to_numpy(pi1[IDX])
            
            mu2_np = unnormalize_thetao(to_numpy(mu2[IDX]))
            sigma2_np = unnormalize_thetao(to_numpy(sigma2[IDX]))
            pi2_np = to_numpy(pi2[IDX])
            
            mu3_np = unnormalize_thetao(to_numpy(mu3[IDX]))
            sigma3_np = unnormalize_thetao(to_numpy(sigma3[IDX]))
            pi3_np = to_numpy(pi3[IDX])
            
            plot_gaussian_mixture_3dist(experiment_folder, USE_AUX, MODEL_TYPE, date, N_c, x_target_np, y_ground_truth_np, mu1_np, sigma1_np, mu2_np, sigma2_np, mu3_np, sigma3_np, pi1_np, pi2_np, pi3_np, x_context_np, y_context_np)
            
        return rmse, avg_NLL
    
    
def plot_sensor_placement_for_paper(ACQ_FNC, experiment_folder, USE_AUX, MODEL_TYPE, model, test_tasks, acquisition_values):
    for test_task in test_tasks:
        # print_task(test_task)
        
        date = test_task['date']
        
        if is_gm(MODEL_TYPE):
            y_pred_mean, y_pred_std, mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, _, _, _ = predict_model(USE_AUX, MODEL_TYPE, model, test_task)
            pi1 = torch.exp(log_pi1)
            pi2 = torch.exp(log_pi2)
        elif is_gm3(MODEL_TYPE):
            y_pred_mean, y_pred_std, mu1, sigma1, log_pi1, mu2, sigma2, log_pi2, mu3, sigma3, log_pi3 = predict_model(USE_AUX, MODEL_TYPE, model, test_task)
            pi1 = torch.exp(log_pi1)
            pi2 = torch.exp(log_pi2)
            pi3 = torch.exp(log_pi3)
        else:
            y_pred_mean, y_pred_std, _, _, _, _, _, _, _, _, _ = predict_model(USE_AUX, MODEL_TYPE, model, test_task)
            
        y_ground_truth = test_task['Y_t']
        y_context = test_task['Y_c']
        
        x_target = test_task['X_t']
        x_context = test_task['X_c']
        
        # only plot first index (first instance of the batch)
        IDX = 0
        
        x_target_np = to_numpy(x_target[IDX]) # convert from X_t torch.Size([1, 19938, 2]) torch.float32 to np (19938, 2)
        longitudes, latitudes = unnormalize_lon_lat(x_target_np[:, 0], x_target_np[:, 1]) # lon and lat respectively
        x_target_np = np.column_stack((longitudes, latitudes))
        
        x_context_np = to_numpy(x_context[IDX]) # convert from X_c torch.Size([1, Nc, 2]) torch.float32 to np (Nc, 2)
        longitudes, latitudes = unnormalize_lon_lat(x_context_np[:, 0], x_context_np[:, 1]) # lon and lat respectively
        x_context_np = np.column_stack((longitudes, latitudes))
        
        y_ground_truth_np = unnormalize_thetao(to_numpy(y_ground_truth[IDX])) # convert from Y_t torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1)
        y_pred_mean_np = unnormalize_thetao(to_numpy(y_pred_mean[IDX])) # convert from Y_pred_mean torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1)
        y_pred_std_np = unnormalize_thetao(to_numpy(y_pred_std[IDX])) # convert from Y_pred_mean torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1) # TODO: what does it mean to unnormalize std?
        
        y_context_np = unnormalize_thetao(to_numpy(y_context[IDX])) # NOTE: this is not used in plot_map for now
        
        N_c = test_task['X_c'].shape[1]
        
        # TODO: you can do this in the main, and avoid rereading from file
        THRESHOLD_LEV = 6
        coast_indices = np.load(f'coast_info/coast_indices_THRESHOLD_LEV={THRESHOLD_LEV}.npy', )
        # print(f'coast_indices {coast_indices}')
        all_indices = np.arange(y_ground_truth_np.shape[0])  # Ntarget_all = 19938
        offshore_indices = np.setdiff1d(all_indices, coast_indices) # Noffshore = 18199
        # print(f'Ncoast={coast_indices.shape[0]} Noffshore={offshore_indices.shape[0]} Ntarget_all={all_indices.shape[0]}')
        
        # eval metrics
        rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks)  # currently num_test_task = 1 so test_tasks have only 1 task, there mean_rmse is the same as rmse
        avg_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks) / x_target_np.shape[0] # divide it by Nt=19938
        coast_rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks, coast_indices)
        coast_avg_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks, coast_indices) / coast_indices.shape[0] # divide it by Nshallow=1739
        offshore_rmse = compute_validation_rmse(USE_AUX, MODEL_TYPE, model, test_tasks, offshore_indices)
        offshore_avg_NLL = compute_NLL(USE_AUX, MODEL_TYPE, model, test_tasks, offshore_indices) / offshore_indices.shape[0] # divide it by Noffshore=18199

        
        if is_gm(MODEL_TYPE):
            mu1_np = unnormalize_thetao(to_numpy(mu1[IDX]))
            sigma1_np = unnormalize_thetao(to_numpy(sigma1[IDX]))
            pi1_np = to_numpy(pi1[IDX])
            
            mu2_np = unnormalize_thetao(to_numpy(mu2[IDX]))
            sigma2_np = unnormalize_thetao(to_numpy(sigma2[IDX]))
            pi2_np = to_numpy(pi2[IDX])
            
            # Aleatoric variance (within-component)
            # formula: alpha*sigma1^2 + (1-alpha)*sigma2^2
            aleatoric_uncertainty = pi1_np * sigma1_np**2 + pi2_np * sigma2_np**2

            # Epistemic variance (between-component)
            # formula: alpha*(1-alpha)*(mu1 - mu2)^2
            epistemic_uncertainty = pi1_np * pi2_np * (mu1_np - mu2_np)**2
    
            NLL_values = get_NLL_values(USE_AUX, MODEL_TYPE, model, test_tasks[0]) # (B, Nt, 1)
            NLL_values = to_numpy(NLL_values[IDX]) # convert from torch.Size([1, 19938, 1]) torch.float32 to np (19938, 1)
            
            
            plot_for_paper(experiment_folder, USE_AUX, MODEL_TYPE, date, N_c,
                           epistemic_uncertainty, aleatoric_uncertainty, NLL_values,
                           x_target_np, y_ground_truth_np, y_pred_mean_np, y_pred_std_np, 
                           acquisition_values, x_context_np, y_context_np, rmse, avg_NLL, 
                           coast_rmse, coast_avg_NLL, offshore_rmse, offshore_avg_NLL, ACQ_FNC=ACQ_FNC)
        
            
            # TODO: plot mu, sigma^2, epistemic, aleatoric, delta_ep
        return rmse, avg_NLL