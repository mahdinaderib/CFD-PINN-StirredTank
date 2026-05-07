import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf


def predict_a_surface(model, sample,  config,  plots_dir, device):
    
    def make_plots(cs, key):
        labels = ["Target", "Prediction", "Absolute error"]
        cmaps = ['jet', 'jet', "viridis"]
        # cmaps = ['seismic', 'seismic', "viridis"]
        idx = idx_liquid
        fs=18
        fig, axes = plt.subplots(1, len(cs), figsize=(10, 10))


        j=0
        c = cs[j]
        vmin = c.min()
        vmax = c.max()
        scatter0 = axes[j].scatter(x, y, c=c, marker='o', cmap=cmaps[j], vmin=vmin, vmax=vmax)
        axes[j].set_aspect('equal')
        cbar = fig.colorbar(scatter0, ax=axes[j],)
        cbar.ax.tick_params(labelsize=fs-5)
        axes[j].set_xticks([])
        axes[j].set_yticks([])
        axes[j].set_ylim([0, y0.max()])
        axes[j].set_xlabel("x", fontsize=fs)
        axes[j].set_ylabel("y", fontsize=fs)
        axes[j].tick_params(axis='both', labelsize=fs) 
        axes[j].set_title(labels[j], fontsize=fs)    

        j=1
        c = cs[j]
        scatter0 = axes[j].scatter(x, y, c=c, marker='o', cmap=cmaps[j], vmin=vmin, vmax=vmax)
        axes[j].set_aspect('equal')
        cbar = fig.colorbar(scatter0, ax=axes[j],)
        cbar.ax.tick_params(labelsize=fs-5)
        axes[j].set_xticks([])
        axes[j].set_yticks([])
        axes[j].set_ylim([0, y0.max()])
        axes[j].set_xlabel("x", fontsize=fs)
        # axes[j].set_ylabel("y", fontsize=fs)
        axes[j].tick_params(axis='both', labelsize=fs) 
        axes[j].set_title(labels[j], fontsize=fs)    

        j=2
        c = cs[j]
        scatter0 = axes[j].scatter(x, y, c=c, marker='o', cmap=cmaps[j], norm=matplotlib.colors.LogNorm()        )
        axes[j].set_aspect('equal')
        cbar = fig.colorbar(scatter0, ax=axes[j])
        cbar.ax.tick_params(labelsize=fs-5)
        axes[j].set_xticks([])
        axes[j].set_yticks([])
        axes[j].set_ylim([0, y0.max()])
        axes[j].set_xlabel("x", fontsize=fs)
        # axes[j].set_ylabel("y", fontsize=fs)
        axes[j].tick_params(axis='both', labelsize=fs) 
        axes[j].set_title(labels[j], fontsize=fs)                    
        
        plt.suptitle(key, fontsize=fs)
        # plt.tight_layout()
        # plt.savefig(os.path.join(plots_dir, key+ ".png"))
        plt.show()
        plt.close()


    input_mean = torch.tensor(config.data.input_mean).to(device)
    input_std = torch.tensor(config.data.input_std).to(device)
    output_mean = torch.tensor(config.data.output_mean).to(device)
    output_std = torch.tensor(config.data.output_std).to(device)

    target_surface = pd.read_csv(sample["surface_slice_path"])
    
    liquid_condition = (target_surface["phase-1-vof"]==1.)
    idx_liquid = np.where(liquid_condition)[0]

    sirring_rate = sample["sr"]
    liquid_height = sample["lh"]

    x0 = target_surface['Points:0']
    y0 = target_surface['Points:1']
    z0 = target_surface['Points:2']

    x = target_surface['Points:0'][idx_liquid]
    y = target_surface['Points:1'][idx_liquid]
    z = target_surface['Points:2'][idx_liquid]

    coords = np.vstack((x0, y0, z0)).T
    target_surface_inputs = np.hstack((coords, sirring_rate+0.*coords[:, [0]],
                                        liquid_height+0.*coords[:, [0]]))
    
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)

    model.eval()
    with torch.no_grad():
        input = (torch.from_numpy(target_surface_inputs) - input_mean.cpu()) / input_std.cpu()
        pred_surface = model.forward(input.to(device))
    pred_surface = pred_surface*output_std.cpu() + output_mean.cpu()

    for j, key in enumerate(config.data.output_keys[:4]):
        target = target_surface[key].to_numpy()
        pred =   pred_surface[:, j].numpy()
        error = np.abs( target- pred)
        make_plots([target[idx_liquid], pred[idx_liquid], error[idx_liquid]], key)

    return print("Done!")

