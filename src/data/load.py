import os
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import scipy.io
from omegaconf import OmegaConf
import random
device = "cuda" if torch.cuda.is_available() else "cpu"


class TripleArrayDataset(Dataset):
    def __init__(self, x, y, x_coll):
        # self.x = torch.tensor(x, dtype=torch.float32).to(device)  # Convert to tensor
        # self.y =torch.tensor(y, dtype=torch.float32).to(device)  # Convert to tensor
        # self.x_coll = torch.tensor(x_coll, dtype=torch.float32).to(device)  # Convert to tensor

        self.x = x
        self.y = y
        self.x_coll = x_coll

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x_sample = self.x[idx]
        y_sample = self.y[idx]

        # coll_idx = idx*len(self.x_coll)//len(self.x)
        # x_coll_sample = self.x_coll[coll_idx]
        x_coll_sample = self.x_coll[idx]

        # print(idx)
        # num_coll_samples = int(len(idx)*self.x_coll.shape[0]//self.x.shape[0])
        # coll_idx = torch.random.choice(self.x_coll.shape[0], num_coll_samples, replace=False)
        # x_coll_sample = self.x_coll[coll_idx]        

        return x_sample, y_sample, x_coll_sample

class ChunkedDataset:
    """ A data loader that can handle arrays in a batch that have different first dimension
        As we might have different number of labeled and residual points in training PINNs
    """
    def __init__(self, x, y, x_stator, x_rotor, batch_size=32, shuffle=True, seed=42, device='cpu'):
        self.set_seed(seed)
        # Convert to PyTorch tensors
        self.x = torch.tensor(x, dtype=torch.float32).to(device)
        self.y = torch.tensor(y, dtype=torch.float32).to(device)
        self.x_stator = torch.tensor(x_stator, dtype=torch.float32).to(device)
        self.x_rotor = torch.tensor(x_rotor, dtype=torch.float32).to(device)

        # Shuffle indices if needed
        self.indices_x = torch.arange(len(self.x))
        self.indices_x_stator = torch.arange(len(self.x_stator))
        self.indices_x_rotor = torch.arange(len(self.x_rotor))
        if shuffle:
            self.indices_x = self.indices_x[torch.randperm(len(self.x))]
            self.indices_x_stator = self.indices_x_stator[torch.randperm(len(self.x_stator))]
            self.indices_x_rotor = self.indices_x_rotor[torch.randperm(len(self.x_rotor))]
        # Split into chunks (batches)
        self.x_chunks = torch.chunk(self.x[self.indices_x], len(self.x) // batch_size)
        self.y_chunks = torch.chunk(self.y[self.indices_x], len(self.y) // batch_size)
        self.x_stator_chunks = torch.chunk(self.x_stator[self.indices_x_stator], len(self.x) // batch_size)
        self.x_rotor_chunks = torch.chunk(self.x_rotor[self.indices_x_rotor], len(self.x) // batch_size)

    def __iter__(self):
        for x_batch, y_batch, x_stator_batch, x_rotor_batch in zip(self.x_chunks, self.y_chunks, self.x_stator_chunks, self.x_rotor_chunks):
            yield x_batch, y_batch, (x_stator_batch, x_rotor_batch)

    def __len__(self):
        return len(self.x_chunks)

    @staticmethod
    def set_seed(seed):
        """Ensures reproducibility for random operations."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)

def from_mat_files(file_names, config, N_data, N_coll):

    input_keys = config.data.input_keys
    parameter_keys = config.data.parameter_keys.keys()
    output_keys = config.data.output_keys
    N_rotor = int(N_coll*config.data.rtap_ratio)        # Number of points in the rotator domain
    N_stator = int(N_coll*(1-config.data.rtap_ratio))    # Number of the points in the stator domain

    inputs = np.empty((0, len(input_keys)+len(parameter_keys)))
    targets = np.empty((0, len(output_keys)))
    inputs_rotor= np.empty((0, len(input_keys)+len(parameter_keys)))
    inputs_stator = np.empty((0, len(input_keys)+len(parameter_keys)))

    for file_name in tqdm(file_names, desc="Loading data ..."):
        data_pth =os.path.join(config.data.dir, file_name)
        data = scipy.io.loadmat(data_pth)
        idx = np.random.choice(100000, N_data , replace=False)
        idx.sort()        
        # Find indices that are in the rotator or stator zones
        # for zone in np.unique(data["cell-zone"]):
        #     sum_idx_zone = np.where(data["cell-zone"]==zone)[0].sum()
        #     print(zone, sum_idx_zone)
        rotor_condition = np.isin(data["cell-zone"], config.data.rotor_zones)
        stator_condition = np.isin(data["cell-zone"], config.data.stator_zones)
        idx_rotor = np.where(rotor_condition)[0]
        idx_stator = np.where(stator_condition)[0]            
        
        liquid_in_rotor_condition = (data["phase-1-vof"]==1.) & np.isin(data["cell-zone"], config.data.rotor_zones)
        liquid_in_stator_condition = (data["phase-1-vof"]==1.) & np.isin(data["cell-zone"], config.data.stator_zones)
        idx_liquid_rotor = np.where(liquid_in_rotor_condition)[0]
        idx_liquid_stator = np.where(liquid_in_stator_condition)[0]            
        idx_coll_rotor = np.random.choice(idx_liquid_rotor, 
                        N_rotor , replace=True)
        idx_coll_rotor.sort() 
        idx_coll_stator = np.random.choice(idx_liquid_stator, 
                        N_stator , replace=True)
        idx_coll_stator.sort()    
        # Find indices that meet the condition
        liquid_condition = (data["phase-1-vof"]==1.)
        idx_liquid = np.where(liquid_condition)[0]
        idx_liquid = np.random.choice(idx_liquid, 
                        N_coll , replace=True)
        idx_liquid.sort() 

        input = np.empty((N_data, 0))
        input_rotor = np.empty((N_rotor, 0))
        input_stator = np.empty((N_stator, 0))
        for key in input_keys: 
            # print(key, data[key].min(), data[key].max())                
            input = np.hstack((input, data[key][idx, :]))
            input_rotor = np.hstack((input_rotor, data[key][idx_coll_rotor, :]))
            input_stator = np.hstack((input_stator, data[key][idx_coll_stator, :]))
        for key in parameter_keys:
            input = np.hstack((input, np.tile(data[key], (N_data, 1))))
            input_rotor = np.hstack((input_rotor, np.random.uniform(config.data.parameter_keys[key]["min"], config.data.parameter_keys[key]["max"], (N_rotor, 1))))
            input_stator = np.hstack((input_stator, np.random.uniform(config.data.parameter_keys[key]["min"], config.data.parameter_keys[key]["max"], (N_stator, 1))))
    
        target = np.hstack([data[key][idx,:] for key in output_keys])

        inputs = np.vstack((inputs, input))
        targets = np.vstack((targets, target))
        inputs_rotor = np.vstack((inputs_rotor, input_rotor))
        inputs_stator = np.vstack((inputs_stator, input_stator))

    if config.data.stdize_inputs:
        if config.data.input_mean:
            input_mean = np.array(config.data.input_mean)
            input_std = np.array(config.data.input_std)
        else: 
            input_mean = inputs.mean(0).tolist()
            input_std =  inputs.std(0).tolist()
            OmegaConf.update(config, "data.input_mean",  input_mean)
            OmegaConf.update(config, "data.input_std",  input_std)
        # print(input_mean, input_std)
        inputs = (inputs - input_mean) / input_std
        inputs_rotor = (inputs_rotor - input_mean) / input_std
        inputs_stator = (inputs_stator - input_mean) / input_std
        print("\n Inputs are standard now!")        

    if config.data.stdize_outputs:
        if config.data.output_mean:
            output_mean = np.array(config.data.output_mean)
            output_std = np.array(config.data.output_std)
        else: 
            output_mean = targets.mean(0).tolist()
            output_std =  targets.std(0).tolist()
            OmegaConf.update(config, "data.output_mean",  output_mean)
            OmegaConf.update(config, "data.output_std",  output_std)

        output_mean = np.array(config.data.output_mean)
        output_std = np.array(config.data.output_std)
        targets = (targets - output_mean) / output_std
        print("Targets are standard now!\n ")

    # print("\n", "inputs.shape: ", inputs.shape, "targets.shape: ", targets.shape, "stator.shape: ", inputs_stator.shape, "rotor.shape: ", inputs_rotor.shape)
    # print("inputs.mean: ", inputs.mean(0), "\n inputs.std: ", inputs.std(0), "stator.std: ", inputs_stator.std(0), "rotor.std: ", inputs_rotor.std(0))
    # print("targets.mean: ", targets.mean(0), "\n targets.std: ", targets.std(0))
    # print("inputs_stator.mean: ", inputs_stator.mean(0), "\n inputs_stator.std: ", inputs_stator.std(0))

    # print("inputs.nan: ", np.isnan(inputs).sum(), "targets.nan: ", np.isnan(targets).sum(), "residuals.nan: ", np.isnan(inputs_stator).sum())
    # print("inputs.isinf: ", np.isinf(inputs).sum(), "targets.isinf: ", np.isinf(targets).sum(), "residuals.isinf: ", np.isinf(inputs_stator).sum(), "\n")

    dataset = ChunkedDataset(inputs, targets, inputs_stator, inputs_rotor, batch_size=config.train.batch_size, shuffle=True,  seed=42, device = device)
    return dataset

def from_a_mat_file(file_names, config, N_data, N_coll):

    input_keys = config.data.input_keys
    parameter_keys = config.data.parameter_keys.keys()
    output_keys = config.data.output_keys
    N_rotor = int(N_coll*config.data.rtap_ratio)        # Number of points in the rotator domain
    N_stator = int(N_coll*(1-config.data.rtap_ratio))    # Number of the points in the stator domain

    inputs = np.empty((0, len(input_keys)+len(parameter_keys)))
    targets = np.empty((0, len(output_keys)))
    colls_rotor= np.empty((0, len(input_keys)+len(parameter_keys)))
    colls_stator = np.empty((0, len(input_keys)+len(parameter_keys)))

    for file_name in tqdm(file_names, desc="Loading data ..."):
        data_pth =os.path.join(config.data.dir, file_name)
        data = scipy.io.loadmat(data_pth)

        idx = np.random.choice(100000, N_data , replace=False)
        idx.sort()        
        # # Find indices that are in the rotator or stator zones
        # for zone in np.unique(data["cell-zone"]):
        #     sum_idx_zone = np.where(data["cell-zone"]==zone)[0].shape
        #     print(zone, sum_idx_zone)
        rotor_condition = np.isin(data["cell-zone"], config.data.rotor_zones)
        stator_condition = np.isin(data["cell-zone"], config.data.stator_zones)
        idx_rotor = np.where(rotor_condition)[0]
        idx_stator = np.where(stator_condition)[0]            
        
        liquid_in_rotor_condition = (data["phase-1-vof"]==1.) & np.isin(data["cell-zone"], config.data.rotor_zones)
        liquid_in_stator_condition = (data["phase-1-vof"]==1.) & np.isin(data["cell-zone"], config.data.stator_zones)
        idx_liquid_rotor = np.where(liquid_in_rotor_condition)[0]
        idx_liquid_stator = np.where(liquid_in_stator_condition)[0]            
        idx_coll_rotor = np.random.choice(idx_liquid_rotor, 
                        N_rotor , replace=True)
        idx_coll_rotor.sort() 
        idx_coll_stator = np.random.choice(idx_liquid_stator, 
                        N_stator , replace=True)
        idx_coll_stator.sort()    

        # Find indices that meet the condition
        liquid_condition = (data["phase-1-vof"]==1.)
        idx_liquid = np.where(liquid_condition)[0]
        idx_liquid = np.random.choice(idx_liquid, 
                        N_coll , replace=True)
        idx_liquid.sort() 

        input = np.empty((N_data, 0))
        coll_rotor = np.empty((N_rotor, 0))
        coll_stator = np.empty((N_stator, 0))
        for key in input_keys: 
            input = np.hstack((input, data[key][idx, :]))
            coll_rotor = np.hstack((coll_rotor, data[key][idx_coll_rotor, :]))
            coll_stator = np.hstack((coll_stator, data[key][idx_coll_stator, :]))
        for key in parameter_keys:
            input = np.hstack((input, np.tile(data[key], (N_data, 1))))
            coll_rotor = np.hstack((coll_rotor, np.tile(data[key], (N_rotor, 1))))
            coll_stator = np.hstack((coll_stator, np.tile(data[key], (N_stator, 1))))

        target = np.hstack([data[key][idx,:] for key in output_keys])

        inputs = np.vstack((inputs, input))
        targets = np.vstack((targets, target))
        colls_rotor = np.vstack((colls_rotor, coll_rotor))
        colls_stator = np.vstack((colls_stator, coll_stator))

        # plot_loaded_dataset(inputs, targets, np.vstack((colls_rotor, colls_stator)), output_keys, config.data.dir+"plots")


    if config.data.stdize_inputs:
        if config.data.input_mean:
            input_mean = np.array(config.data.input_mean)
            input_std = np.array(config.data.input_std)
            print("\n Input mean and std are given! \n")
        else: 
            input_mean = inputs.mean(0).tolist()
            input_std =  inputs.std(0).tolist()
            OmegaConf.update(config, "data.input_mean",  input_mean)
            OmegaConf.update(config, "data.input_std",  input_std)
            print("\n Input mean and std are not given! \n")
        # print(input_mean, input_std)

        # print("\n Before preprocessing: ")
        # input_min =  inputs.min(0).tolist()
        # input_max =  inputs.max(0).tolist()
        # print("inputs.mean: ", input_mean, "\n inputs.std: ", input_std, "\n inputs.max: ", input_max, "\n inputs.min: ", input_min)

        inputs = (inputs - input_mean) / input_std
        colls_rotor = (colls_rotor - input_mean) / input_std
        colls_stator = (colls_stator - input_mean) / input_std
        print("\n Inputs are standard now!")        
        # print("inputs.shape: ", inputs.shape, "targets.shape: ", targets.shape, "stator.shape: ", colls_stator.shape, "rotor.shape: ", colls_rotor.shape)
        # print("inputs.mean: ", inputs.mean(0), "\n inputs.std: ", inputs.std(0), "stator.std: ", colls_stator.std(0), "rotor.std: ", colls_rotor.std(0))
        # print("inputs.nan: ", np.isnan(inputs).sum(), "targets.nan: ", np.isnan(targets).sum(), "residuals.nan: ", np.isnan(colls_stator).sum())
        # print("inputs.isinf: ", np.isinf(inputs).sum(), "targets.isinf: ", np.isinf(targets).sum(), "residuals.isinf: ", np.isinf(colls_stator).sum(), "\n")
        # print("inputs_stator.mean: ", colls_stator.mean(0), "\n inputs_stator.std: ", colls_stator.std(0))


    if config.data.stdize_outputs:
        if config.data.output_mean:
            output_mean = np.array(config.data.output_mean)
            output_std = np.array(config.data.output_std)
        else: 
            output_mean = targets.mean(0).tolist()
            output_std =  targets.std(0).tolist()

            OmegaConf.update(config, "data.output_mean",  output_mean)
            OmegaConf.update(config, "data.output_std",  output_std)

        # print("\n Before preprocessing: ")
        # output_min = targets.min(0).tolist()
        # output_max = targets.max(0).tolist()
        # print("targets.mean: ", output_mean, "\n targets.std: ", output_std, "\n targets.max: ", output_max, "\n targets.min: ", output_min)

        output_mean = np.array(config.data.output_mean)
        output_std = np.array(config.data.output_std)
        targets = (targets - output_mean) / output_std
        print("Targets are standard now!\n ")
        # print("targets.mean: ", targets.mean(0), "\n targets.std: ", targets.std(0), "\n")


    # dataset = TripleArrayDataset(inputs, targets, inputs_coll)
    # dataset = DataLoader(dataset, batch_size=config.train.batch_size, shuffle=True,  worker_init_fn=np.random.seed(42))
    dataset = ChunkedDataset(inputs, targets, colls_stator, colls_rotor, batch_size=config.train.batch_size, shuffle=True,  seed=42, device = device)
    return dataset#, inputs, targets, inputs_coll
