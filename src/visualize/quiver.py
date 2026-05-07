import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

def predict_a_surface(model, sample,  config,  plots_dir, device):
    
    def make_plots(x, y, z, u, v ,w, XZ, U, V, W):
        labels = ["Target", "Prediction", "Absolute error"]
        cmaps = ['jet', 'jet', "viridis"]
        # cmaps = ['seismic', 'seismic', "viridis"]
        idx = idx_liquid
        fs=18
        fig, axe = plt.subplots(1, 1, figsize=(5, 20))

        xz = np.sign(x) * np.sqrt(x**2 + z**2)
        u_h = (u + w) / np.sqrt(2)

        eps = 1e-10 # Small constant to prevent division by zero
        magnitude = np.sqrt(u_h**2 + v**2)
        u_norm = u_h / (magnitude + eps)
        v_norm = v / (magnitude + eps)

        skip = 5  # Lower this number to get MORE arrows (1 = every point)
        arrow_scale = 600 # DECREASE this to make arrows LONGER

        # scatter0 = axe.scatter(xz, y, c=magnitude, 
        #                        marker='o', cmap="viridis", 
        #                        )
      
        q = axe.quiver(xz[::skip], y[::skip], 
                    u_norm[::skip], v_norm[::skip], 
                    magnitude[::skip], 
                    cmap='viridis',
                    pivot='mid',      # Centering them makes the density look more uniform
                    # units='inches',   # 'inches' or 'width' is often more predictable than 'dots'
                    scale=arrow_scale, 
                    width=0.015)
        axe.set_aspect('equal')
        # cbar = fig.colorbar(scatter0, ax=axes[j],)
        # cbar.ax.tick_params(labelsize=fs-5)
        axe.set_xticks([])
        axe.set_yticks([])
        axe.set_ylim([0, y0.max()])
        # axe.set_xlabel("x", fontsize=fs)
        # axe.set_ylabel("y", fontsize=fs)
        # axe.tick_params(axis='both', labelsize=fs) 
        # axe.set_title(f"Stirring rate: {sample["sr"]}rpm, liquid height: {sample["lh"]}m ", fontsize=fs)    
        # plt.suptitle(f"{sample["sr"]} rpm",  fontsize=fs)
        # plt.tight_layout()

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

    # model.eval()
    # with torch.no_grad():
    #     input = (torch.from_numpy(target_surface_inputs) - input_mean.cpu()) / input_std.cpu()
    #     pred_surface = model.forward(input.to(device))
    # pred_surface = pred_surface*output_std.cpu() + output_mean.cpu()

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
    #   output_keys: [phase-1-vof, phase-1-x-velocity, phase-1-y-velocity, phase-1-z-velocity, 
    #             phase-2-vof, phase-2-x-velocity, phase-2-y-velocity, phase-2-z-velocity, Pressure, "TurbulentDissipationRate","TurbulentEnergyKinetic"] #absolute-pressure

    tree = cKDTree(np.c_[xz, y])
    dist, _ = tree.query(np.c_[XZ.ravel(), Y.ravel()])
    dist = dist.reshape(XZ.shape)
    threshold = 0.04  # Adjust this based on your point density
    dist = dist.flatten()
    u[dist > threshold] = np.nan
    v[dist > threshold] = np.nan
    w[dist > threshold] = np.nan

    x,y,z = x_coords, y_coords, z_coords
    x[dist > threshold] = np.nan
    y[dist > threshold] = np.nan
    z[dist > threshold] = np.nan


    indices = np.arange(len(x))
    # 2. Shuffle the index array randomly
    np.random.shuffle(indices)
    # 3. Reassign all arrays using the shuffled indices
    x = x[indices]
    y = y[indices]
    z = z[indices]
    u = u[indices]
    v = v[indices]
    w = w[indices]

    make_plots(x, y, z, u, v ,w, XZ, U, V, W)

    return print("Done!")

