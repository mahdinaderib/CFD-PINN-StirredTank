"""
Project: CFD-PINN-StirredTank
Module: train

Description:
Given an input config file for the model. After loading the corresponding dataset and building the model, it trains the model 
and evaluates and generates reports in the model directory.

Workflow:
1. Parse configuration
2. Initialize dataset and model
3. Construct physics-informed loss
4. Train model
5. Save checkpoints and logs


Reference:
"Accelerated and data-efficient flow prediction in stirred tanks via physics-informed learning"
Authors: Mahdi Naderibeni, Liang Wu, David M.J. Tax

Author: M.Naderibeni
Created: 04 May 2026
"""


import os
import numpy as np
import torch
from datetime import datetime
import sys
import wandb
from omegaconf import OmegaConf
from torch.utils.data import random_split
import random
from src import models, data
from src.models.mlp import MLP

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

if __name__ == "__main__":
    cfg = OmegaConf.load(sys.argv[1])

    ## set data loader's seed    
    seed = cfg.data.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)   
    random.seed(seed)
                
    data_dir = cfg.data.dir
    data_file_names = [f for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))]

    # Compute split lengths
    n_total = len(data_file_names)
    n_test = int(cfg.data.test_ratio * n_total)
    n_train = int(cfg.data.train_ratio * n_total) 
    n_eval = n_total - n_test - n_train
    # Perform the split
    test_data_file_names, train_data_file_names, eval_data_file_names = random_split(data_file_names, [n_test, n_train, n_eval], generator=torch.Generator().manual_seed(cfg.data.seed))

    print("train_data_keys: ", list(train_data_file_names))
    print("test_data_keys: ", list(test_data_file_names))
    
    train_dataset = data.load.from_mat_files(list(train_data_file_names), cfg, 
                                                        N_data = cfg.data.N_train_per_condition, N_coll = cfg.data.N_coll_per_condition)
    test_dataset= data.load.from_mat_files(list(test_data_file_names), cfg, 
                                                       N_data = cfg.data.N_test_per_condition, N_coll = cfg.data.N_test_per_condition)

    cfg.data.update({
        "train_data_file_names": list(train_data_file_names),
        "test_data_file_names":  list(test_data_file_names),
        "eval_data_file_names":  list(eval_data_file_names)})    
    # ------------------------------------------------------------
    ## set model's seed
    seed = cfg.model.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)   

    constraints_str = "_".join(f"{cfg.model.training_constraints[key]*(key[0]+key[-1])}" for key in cfg.model.training_constraints.keys())
    job_name = (f"{cfg.job_name}_{cfg.model.hidden_features}by{cfg.model.hidden_layers}_"
                f"{constraints_str}_{cfg.model.activation}_"
                f"r{cfg.data.train_ratio}_"
                f"N{cfg.data.N_train_per_condition // 1000}k_"
                f"Nr{cfg.data.N_coll_per_condition // 1000}k_"
                f"Nt{cfg.data.N_test_per_condition // 1000}k_"
                f"s{cfg.model.seed}" )

    if cfg.wandb_mode == 'online':
        wandb.init(project=cfg.project_name, name= job_name
                , dir = cfg.model.save_dir)

    model_dir = os.path.join(cfg.model.save_dir, cfg.project_name,  job_name)

    if not os.path.exists(model_dir):
            os.makedirs(model_dir)

    model = MLP(cfg.model.in_features, cfg.model.hidden_features,
                cfg.model.hidden_layers, cfg.model.out_features,
                cfg.model.outermost_linear, feature_map = cfg.model.fourier_feature,
                activation_type = cfg.model.activation)

    model.to(device)
    print(model) 
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params}")

    pde = models.rans.RANS_MRF_K_OMEGA(config=cfg)
    pde.train_function(model, train_dataset, test_dataset, config_file = cfg, save_dir=model_dir)
    # model.train_func(train_dataloader=train_dataset, test_dataloader=test_dataset, config_file = cfg, save_dir=model_dir)

    if cfg.train.save:
        torch.save(model.state_dict(), os.path.join(model_dir, 'model.pth'))
        with open(os.path.join(model_dir,"config.yml"), 'w+') as file:
            OmegaConf.save(cfg, file)

    del train_dataset, test_dataset
    pde.evaluate_model(model, config_file = cfg, dir=model_dir)
    if cfg.wandb_mode == 'online':
        wandb.finish()  
