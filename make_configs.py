

"""
Project: CFD-PINN-StirredTank
Module: make_configs

Description:
A tool for automating model config_file generation

Reference:
"Accelerated and data-efficient flow prediction in stirred tanks via physics-informed learning"
Authors: Mahdi Naderibeni, Liang Wu, David M.J. Tax

Author: M.Naderibeni
Created: 04 May 2026
"""

import os
import sys
import itertools
from omegaconf import OmegaConf

if __name__ == "__main__":
    base_config = OmegaConf.load(sys.argv[1])

    config_dir = "./configs"
    base_config.model.save_dir = "./models"
    base_config.data.dir = "./data"

    # Define hyperparameters and possible values
    jobs_prefix = "fmlp"
    param_grid = {
                'model.hidden_features':[100],
                'model.hidden_layers':[10],
                'data.N_train_per_condition':[100000],
                'data.train_ratio':[0.1, .25, 0.5, 0.75],    #corresponding to 7, 18, 36, 54 samples
                # 'data.N_coll_per_condition':[100000, 200000],
                # "model.training_constraints.Continuity": [False],
                # "model.training_constraints.Momentum_x": [False],    
                # "model.training_constraints.Momentum_y": [False],
                # "model.training_constraints.Momentum_z": [False],
                # "model.training_constraints.Transport_k-om": [False],
                    'model.seed':[0, 10, 1e2, 2e2, 3e2, 4e2, 5e2, 6e2, 1e3, 1e6],
                    }

    param_combinations = list(itertools.product(*param_grid.values()))
    print(len(param_combinations))
    output_dir = "{}/{}".format(config_dir, base_config.project_name)
    os.makedirs(output_dir, exist_ok=True)

    jobs = []
    config_id = 0
    for combination in param_combinations:
        config = base_config.copy()
        OmegaConf.update(config, "job_name", jobs_prefix)
        for key, par in zip(param_grid.keys(), combination):
            OmegaConf.update(config, key, par)
        # Generate a unique filename
        config_filename = f"{jobs_prefix}_{config_id}.yaml"
        config_path = os.path.join(output_dir, config_filename)
        with open(config_path, 'w+') as file:
            OmegaConf.save(config, file)
        # print(f"Generated: {config_path}")
        job = f"sbatch -J {jobs_prefix}{config_id} gpu_hpc train.py {config_dir}/{base_config.project_name}/{jobs_prefix}_{config_id}.yaml" + " \n"
        jobs.append(job)
        # print(job)
        print(f"A config saved to {config_dir}/{base_config.project_name}/{jobs_prefix}{config_id}.yaml")
        config_id += 1

    with open(f"{config_dir}/{base_config.project_name}/jobs_{jobs_prefix}.txt", "w") as f:
        f.writelines(jobs)







