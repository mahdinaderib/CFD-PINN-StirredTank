import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

def predict_a_surface(model, sample,  config,  plots_dir, device):
    
    def make_plots(XZ, U, V, W):
        fig, axe = plt.subplots(1, 1, figsize=(5, 20))
        fig.tight_layout(pad=0.05)

        U_H = (U + W) / np.sqrt(2)
        MAGNITUDE = np.sqrt(U_H**2 + V**2)
        strm = axe.streamplot(
            XZ, Y,          # grid (must be 2D or 1D monotonic)
            U_H, V,           # vector field (NOT normalized if you want physics)
            cmap='viridis',
            density=5,    # key control: >1 = more lines, <1 = fewer
            linewidth=1,    # can also map to magnitude if desired
            arrowsize=0.5
        )        
        axe.set_aspect('equal')
        axe.set_xticks([])
        axe.set_yticks([])
        axe.set_ylim([0, y0.max()])
        plt.tight_layout()
        plt.axis('off') # Removes the box, ticks, and labels
        plt.savefig(os.path.join(plots_dir, f"{sample["sr"]:.2f}rpm_{sample["lh"]:.2f}m"+ ".png"),
                    # transparent=True,
                    # dpi=300
                    )
        plt.show()
        plt.close()


    input_mean = torch.tensor(config.data.input_mean).to(device)
    input_std = torch.tensor(config.data.input_std).to(device)
    output_mean = torch.tensor(config.data.output_mean).to(device)
    output_std = torch.tensor(config.data.output_std).to(device)

    target_surface = pd.read_csv(sample["surface_slice_path"])
    
    liquid_condition = (target_surface["phase-1-vof"]==1.)
    liquid_condition = (target_surface["Points:1"]<1.1*sample["lh"])  
    idx_liquid = np.where(liquid_condition)[0]


    sirring_rate = sample["sr"]
    liquid_height = sample["lh"]

    x0 = target_surface['Points:0']
    y0 = target_surface['Points:1']
    z0 = target_surface['Points:2']

    x = target_surface['Points:0'][idx_liquid]
    y = target_surface['Points:1'][idx_liquid]
    z = target_surface['Points:2'][idx_liquid]

    coords = np.vstack((x, y, z)).T
    target_surface_inputs = np.hstack((coords, sirring_rate+0.*coords[:, [0]],
                                        liquid_height+0.*coords[:, [0]]))
    
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)

    xz = np.sign(x) * np.sqrt(x**2 + z**2)
    side_range = np.linspace(xz.min(), xz.max(), 500) 
    y_range = np.linspace(y.min(), y.max(), 1000)
    XZ, Y = np.meshgrid(side_range, y_range)    
    x_coords = XZ.flatten() / np.sqrt(2)
    z_coords = XZ.flatten() / np.sqrt(2)
    y_coords = Y.flatten()

    coords = np.vstack((x_coords, y_coords, z_coords)).T
    target_surface_inputs = np.hstack((coords, sirring_rate+0.*coords[:, [0]],
                                        liquid_height+0.*coords[:, [0]]))
    model.eval()
    with torch.no_grad():
        input = (torch.from_numpy(target_surface_inputs) - input_mean.cpu()) / input_std.cpu()
        pred_surface = model.forward(input.to(device))
    pred_surface = pred_surface*output_std.cpu() + output_mean.cpu()
    
    u = pred_surface[:, 1]
    v = pred_surface[:, 2]
    w = pred_surface[:, 3]

    U, V, W = u.reshape(XZ.shape), v.reshape(XZ.shape), w.reshape(XZ.shape)

    make_plots(XZ, U, V, W)

    return print("Done!")

