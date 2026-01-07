from utils import get_device, parse_args, is_shared_bandwidth, is_gm, get_unique_folder_name
from train import train_model
from eval import load_model, eval_model_and_plot, compute_and_plot_Nc_vs_RMSE
from data import generate_tasks, normalize_dataset, normalize_depth_dataset, create_aux_context_set
from baltic_sea_data import read_data, read_depth_data
import torch

DATA_RANGE = ("1993-01-01", "2023-12-31")
TRAIN_RANGE = ("1993-01-01", "2018-12-31") # 26 years * 365 days = 9490 days + 6 days = 9496 days
VALIDATION_RANGE =  ("2019-01-01", "2021-12-31") # 3 years * 365 days = 1095 days + 1 day = 1096 days
TEST_RANGE = ("2022-01-01", "2022-01-01") # TODO: ("2022-01-01", "2023-12-31") = 2 years * 365 days = 730 days

LATITUDE_RANGE = (53.0, 58.0)
LONGITUDE_RANGE = (9.0, 14.0)

NUM_TRAIN_TASK = 256 # 9496 # TODO: if we increase number of train task, we can converge to the real data distributions better # TODO: instead of random sampling, you can sample from each day twice or something, uniform/quota sampling
NUM_VALIDATION_TASK = 150 #1096
NUM_TEST_TASK = 1

NC_TRAIN_RANGE = (5, 500) # (5, 500) # TODO: what happens if we increase it?
NC_VALIDATION_RANGE = (5, 500) # (5, 500)
NC_TEST_RANGE = (10, 11)


# HYPERPARAMS
NUM_EPOCHS = 500
LR = 8e-5
H, W = 168, 184
EPSILON = 1e-5
ENCODER_BANDWIDTH = 0.003378378
ENCODER_AUX_BANDWIDTH = 0.003378378
DECODER_BANDWIDTH = 0.006756757
IS_SIGMOID_ON = False # if it is True, apply sigmoid on density channel
# BATCH_SIZE = None # TODO: In DeepSensor library it defaults to None. If None, no batching is performed.


# TODO: send  args to the functions
# TODO: you can write logger for prints
def main_train(USE_AUX, MODEL_TYPE, MODEL_NAME, norm_baltic_sea_dataset, aux_context_set, device, load_init_model_unique_id, experiment_folder):
    train_tasks = generate_tasks(USE_AUX, norm_baltic_sea_dataset, aux_context_set, TRAIN_RANGE, NUM_TRAIN_TASK, NC_TRAIN_RANGE, device=device) # prepare training data, after generating the train tasks you will use them in the epochs
    validation_tasks = generate_tasks(USE_AUX, norm_baltic_sea_dataset, aux_context_set, VALIDATION_RANGE, NUM_VALIDATION_TASK, NC_VALIDATION_RANGE, device=device)
    test_tasks = generate_tasks(USE_AUX, norm_baltic_sea_dataset, aux_context_set, TEST_RANGE, NUM_TEST_TASK, NC_TEST_RANGE, device=device) # NOTE: not necessary
    
    train_model(experiment_folder, USE_AUX, MODEL_TYPE, train_tasks, validation_tasks, test_tasks, num_epochs=NUM_EPOCHS, lr=LR, H=H, W=W, epsilon=EPSILON, encoder_bandwidth=ENCODER_BANDWIDTH, encoder_aux_bandwidth=ENCODER_AUX_BANDWIDTH, decoder_bandwidth=DECODER_BANDWIDTH, is_sigmoid_on=IS_SIGMOID_ON, device=device, load_init_model_unique_id=load_init_model_unique_id) # TODO: later send batch_size=BATCH_SIZE


def main_eval(USE_AUX, MODEL_TYPE, MODEL_NAME, norm_baltic_sea_dataset, aux_context_set, device, experiment_folder):
    model = load_model(experiment_folder, USE_AUX, MODEL_TYPE, device, MODEL_NAME, H=H, W=W, epsilon=EPSILON, encoder_bandwidth=ENCODER_BANDWIDTH, encoder_aux_bandwidth=ENCODER_AUX_BANDWIDTH, decoder_bandwidth=DECODER_BANDWIDTH, is_sigmoid_on=IS_SIGMOID_ON)
    
    # plot maps with 10 different values of Nc on date 2022-01-01
    for i in range(0, 11):
        NC_TEST_RANGE = (i, i+1)
        test_tasks = generate_tasks(USE_AUX, norm_baltic_sea_dataset, aux_context_set, TEST_RANGE, NUM_TEST_TASK, NC_TEST_RANGE, device=device)
        eval_model_and_plot(experiment_folder, USE_AUX, MODEL_TYPE, model, test_tasks)
    
    # compute_and_plot_Nc_vs_RMSE(USE_AUX, MODEL_TYPE, model, norm_baltic_sea_dataset, aux_context_set, device)
    
    '''
    print(f'MODEL_NAME {MODEL_NAME}')
    print(f'MODEL_TYPE {MODEL_TYPE}')
    print(f'Encoder bandwidth: {torch.exp(model.encoder.bandwidth)}')
    if is_gm(MODEL_TYPE):
        if is_shared_bandwidth(MODEL_TYPE):
            print(f'Dist1&Dist2 bandwidth: {torch.exp(model.first_dist.bandwidth)} & {torch.exp(model.second_dist.bandwidth)}')
        else:
            print(f'Dist1 bandwidth: {torch.exp(model.first_dist.bandwidth)} & Dist2 bandwidth: {torch.exp(model.second_dist.bandwidth)}')
    else:
        print(f'Dist1 bandwidth: {torch.exp(model.first_dist.bandwidth)}')
    '''
    # compute_expected_error(model, USE_AUX, MODEL_TYPE, MODEL_NAME, norm_baltic_sea_dataset, aux_context_set, device)


def main():
    args = parse_args()
    print(f'args {args}')
    
    USE_AUX = args.use_aux
    MODEL_TYPE = args.model_type
    if USE_AUX:
        MODEL_NAME = f'aux{MODEL_TYPE}model.pt' # model to be loaded
    else:
        MODEL_NAME = f'{MODEL_TYPE}model.pt' # model to be loaded
        
    if args.experiment_folder == None:
        args.experiment_folder = get_unique_folder_name()
    print(f'experiment_folder {args.experiment_folder}')
    
    device = get_device() # TODO: move this to utils
    print(f'device {device}')
    
    baltic_sea_dataset = read_data(DATA_RANGE, LATITUDE_RANGE, LONGITUDE_RANGE) # N_LON = 179, N_LAT=265
    # print(f'\nbaltic_sea_dataset {baltic_sea_dataset}\n')
    
    norm_baltic_sea_dataset = normalize_dataset(baltic_sea_dataset)
    print(f'\nnorm_baltic_sea_dataset {norm_baltic_sea_dataset}\n')
    
    aux_context_set = None
    if USE_AUX:
        print(f'\nAUXILIARY VARIABLES')
        
        depth_dataset = read_depth_data(LATITUDE_RANGE, LONGITUDE_RANGE)
        # print(f'\ndepth_dataset {depth_dataset}')
        norm_depth_dataset = normalize_depth_dataset(depth_dataset)
        print(f'\nnorm_depth_dataset {norm_depth_dataset}\n')
        
        aux_context_set = create_aux_context_set(norm_baltic_sea_dataset, norm_depth_dataset)
        print(f'\naux_context_set {aux_context_set}\n')
    
    if args.train: main_train(USE_AUX, MODEL_TYPE, MODEL_NAME, norm_baltic_sea_dataset, aux_context_set, device, load_init_model_unique_id=args.load_init_model_unique_id, experiment_folder=args.experiment_folder)
    else: main_eval(USE_AUX, MODEL_TYPE, MODEL_NAME, norm_baltic_sea_dataset, aux_context_set, device, experiment_folder=args.experiment_folder)

if __name__ == '__main__':
    main()