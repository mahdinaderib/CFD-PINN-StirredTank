"""
Project: CFD-PINN-StirredTank
Module: src.cfd_tools.predict

Description:
contains tools for predicting flow fileds in the format of CFD solvera

Reference:
"Accelerated and data-efficient flow prediction in stirred tanks via physics-informed learning"
Authors: Mahdi Naderibeni, Liang Wu, David M.J. Tax

Author: M.Naderibeni
Created: 04 May 2026
"""


import os
import numpy as np
import torch
import pandas as pd


def full_flow_field(model, pde, dir_models, model_name, config, coords_path, parameters, sample_name, device):
    def correct_volume_fraction(array, headers):
        # Example column names that must sum to 1
        col1_name = 'phase-1-vof'
        col2_name = 'phase-2-vof'

        # Get their indices
        col1_idx = headers.index(col1_name)
        col2_idx = headers.index(col2_name)

        # Extract the two columns and clip values between 0 and 1
        cols = np.clip(array[:, [col1_idx, col2_idx]], 0, 1)

        cols = cols/cols.sum(1)[:, np.newaxis]

        # Put them back into the original array
        array[:, [col1_idx, col2_idx]] = cols

        # print(cols.min(0), cols.max(0), cols.sum(1).min(), cols.sum(1).max())
        # exit()
        return array

    output_keys = list(config.data.output_keys)
    input_keys = list(config.data.input_keys)
    parameter_keys = list(config.data.parameter_keys)
    
    coords = pd.read_csv(coords_path)

    stirring_rate = parameters[0]
    liquid_height = parameters[1]

    x = coords['x']#    x = coords['Points:0']
    y = coords['y']#    y = coords['Points:1']
    z = coords['z']#    z = coords['Points:2']
    coords = np.vstack((x, y, z)).T
    inputs_full = np.hstack((coords, stirring_rate+0.*coords[:, [0]] , liquid_height+0.*coords[:, [0]]))
    
    plots_dir = os.path.join(dir_models, "from_ML", model_name)#, )

    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)

    model.eval()
    with torch.no_grad():
        inputs_full = (torch.from_numpy(inputs_full) - pde.input_mean.cpu()) / pde.input_std.cpu()
        pred_full = model.forward(inputs_full.to(device))
    pred_full = pred_full*pde.output_std + pde.output_mean

    pred_full = correct_volume_fraction(pred_full.cpu().numpy(), output_keys)
    headers = input_keys + parameter_keys+ output_keys
    
    headers = ["x","y","z","mp-1", "x-velocity-1","y-velocity-1","z-velocity-1", "mp-2", "x-velocity-2","y-velocity-2","z-velocity-2", "pressure","omega","k"]

    df = pd.DataFrame(np.hstack((coords, pred_full )), columns=headers)
    with open(os.path.join(plots_dir, f"pred_{sample_name.removesuffix(".mat")}.ip"), "w") as f:
        f.write("3\n")
        f.write("3\n")
        f.write(f"{df.shape[0]}\n")  # Number of rows
        f.write(f"{df.shape[1] - 3}\n")  # Number of variables (excluding first 3 columns)
        for col in df.columns[3:]:
            f.write(f"{col}\n")
        for col in df.columns:
            f.write("(")
            for value in df[col].values:

                f.write(f"{value:.17e}\n")  # Scientific notation with 6 decimal places

            f.write(")\n")
    del df
    print(f"ansys fluent interpolation file: {f"pred_{stirring_rate}rpm_{liquid_height}h.ip"} created successfully!")

