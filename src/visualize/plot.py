import os
import matplotlib.pyplot as plt
import math
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

def loaded_dataset(inputs, targets, residuals, output_keys, plot_dir=None):
    def plot_targets_3d(inputs, targets, residual, output_keys, plot_dir=None):
        # Using the full 3D coordinates (not sliced by sigma unless you want to)
        x, y, z = inputs[:, 0], inputs[:, 2], inputs[:, 1]
        
        n_cols = 2
        n_keys = len(output_keys) 
        n_rows = math.ceil(n_keys / n_cols)
        
        # Increase width slightly for 3D plots to accommodate labels
        fig = plt.figure(figsize=(15, 7 * n_rows))
        
        cmap = 'seismic'
        fs = 14

        for j, key in enumerate(output_keys):
            # Create a 3D subplot in the grid
            ax = fig.add_subplot(n_rows, n_cols, j + 1, projection='3d')
            
            c = targets[:, j]
            vmin, vmax = c.min(), c.max()
            
            # Plotting x, y, z with color c
            scatter0 = ax.scatter(x, y, z, c=c, marker='o', cmap=cmap, 
                                vmin=vmin, vmax=vmax, s=2, alpha=0.6)
            
            # Ensure the subplot stays a neat cube
            ax.set_box_aspect((1, 1, 1))
            
            # Colorbar configuration
            cbar = fig.colorbar(scatter0, ax=ax, shrink=0.6, pad=0.1)
            cbar.ax.tick_params(labelsize=fs-2)
            
            # Standard labels
            ax.set_xlabel("x", fontsize=fs)
            ax.set_ylabel("y", fontsize=fs)
            ax.set_zlabel("z", fontsize=fs)
            ax.set_title(key, fontsize=fs)
            ax.set_aspect('equal')
            ax.set_box_aspect((1, 1, 4))
            # Sync the vertical axis (z) range
            ax.set_zlim([0, z.max()])

        plt.tight_layout()
        
        if plot_dir:
            os.makedirs(plot_dir, exist_ok=True)
            plt.savefig(os.path.join(plot_dir, "loaded_training_data_3d.png"), bbox_inches='tight')
        
        plt.show()
        plt.close()

    def scatter_points_3d(inputs, residual, output_keys, plot_dir=None):
        # Filtering points near the z-plane (as per your original logic)

        fs = 10
        # Use projection='3d' for both axes
        fig = plt.figure(figsize=(12, 6))
        
        # --- Subplot 1: Labeled Points ---
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        x, y, z = inputs[:, 0], inputs[:, 2], inputs[:, 1]
        # In 3D, we pass x, y, and z
        sc1 = ax1.scatter(x, y,z, c=inputs[:, 3], marker='o', s=10)
        ax1.set_aspect('equal')
        ax1.set_box_aspect((1, 1, 4))
        ax1.set_xlabel("x", fontsize=fs)
        ax1.set_ylabel("y", fontsize=fs)
        ax1.set_zlabel("z", fontsize=fs)
        ax1.set_title("Labeled Points", fontsize=fs)
        # Optional: Fix the height view to match your vessel scale
        ax1.set_zlim([0, z.max()])

        # --- Subplot 2: Residual Points ---
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        xr, yr, zr = residual[:, 0], residual[:, 2], residual[:, 1]
        sc2 = ax2.scatter(xr, yr, zr, c=residual[:, 3], marker='o', s=10)
        ax2.set_aspect('equal')
        ax2.set_box_aspect((1, 1, 4))
        ax2.set_xlabel("x", fontsize=fs)
        ax2.set_ylabel("y", fontsize=fs)
        ax2.set_zlabel("z", fontsize=fs)
        ax2.set_title("Residual Points", fontsize=fs)
        ax2.set_zlim([0, z.max()])

        plt.tight_layout()
        
        if plot_dir:
            os.makedirs(plot_dir, exist_ok=True)
            plt.savefig(os.path.join(plot_dir, "loaded_training_data_3d.png"))
        
        plt.show()
        plt.close()
                
    plot_targets_3d(inputs, targets, residuals, output_keys)
    # scatter_points_3d(inputs, residuals, output_keys)


def average_predictions(dir_models, model_groups, lgnds, group_plot_folder, sample_name):

        def  make_height_plots(groups_df, lgnds, plot_columns ):
            plot_titles = {"phase-1-vof":"\\alpha", "phase-1-x-velocity":"u", "phase-1-y-velocity":"v", "phase-1-z-velocity":"w", "Pressure":"p", "TurbulentDissipationRate":"\\omega","TurbulentEnergyKinetic":"k"}
            fs=25
            styles = ["o--", "s--", "^--", "d--", "p--"]

            fig, axes = plt.subplots(1, len(plot_columns), figsize=(4*len(plot_columns), 14))
            for j, column in enumerate(plot_columns):
                x = groups_df.loc[lgnds[0]][column+"-target"].groupby(level=1).mean()  # Average of df1 subgroups
                y = groups_df.loc[lgnds[0]][ "height"].groupby(level=1).mean()  # Average of df1 subgroups
                axes[j].plot(x.values, y.values, 'k', linewidth=1, label="target")
                for i, lgnd in enumerate(lgnds):
                    x = groups_df.loc[lgnd][column+"-pred"].groupby(level=1).mean()  # Average of df1 subgroups
                    is_test = groups_df.loc[lgnd]["is_test"].mean()  # Average of df1 subgroups
                    
                    test_train_label = "" if is_test == 1 else ", train"
                    axes[j].plot(x.values, y.values,  styles[i], linewidth=1, markersize = 3, label=f"{lgnd+test_train_label}")
                    axes[j].set_ylim([0, 8.7])
                    axes[j].tick_params(axis='both', labelsize=fs) 
                    axes[j].set_title(column, fontsize=fs-5)    
                    if j==0:
                        axes[j].set_ylabel('Tank Height [m]', fontsize=fs)
                    else: 
                        axes[j].set_yticks([])
                    axes[j].set_xlabel(f"$|\\bar{{{plot_titles[column]}}}|$", fontsize=fs-2)
                    axes[j].grid(True, axis='x')
                    # axes[j].set_xlim([0, 30])
                
            plt.tight_layout()
            plt.legend(fontsize=fs)
            os.makedirs(os.path.join(dir_models, group_plot_folder ), exist_ok=True)
            plt.savefig(os.path.join(dir_models, group_plot_folder, sample_name+".png"))
            print(os.path.join(dir_models,group_plot_folder,sample_name+".png"))
            plt.close()
            
        def  make_height_error_plots(groups_df, lgnds, plot_columns ):
            from scipy.ndimage import gaussian_filter1d
            fs=25
            sigma = 3
            styles = ["o--", "s--", "^--", "d--", "p--"]
            fig, axes = plt.subplots(1, len(plot_columns), figsize=(4*len(plot_columns), 14))
            for j, column in enumerate(plot_columns):
                x0 = groups_df.loc[lgnds[0]][column+"-target"].groupby(level=1).mean()  # Average of df1 subgroups
                x0_smooth = gaussian_filter1d(x0, sigma=sigma)  # Adjust sigma for smoothness
                y = groups_df.loc[lgnds[0]][ "height"].groupby(level=1).mean()  # Average of df1 subgroups
                # axes[j].plot(x.values, y.values, 'k', linewidth=2, label="target")
                for i, lgnd in enumerate(lgnds):
                    x = groups_df.loc[lgnd][column+"-pred"].groupby(level=1).mean()  # Average of df1 subgroups
                    x_smooth = gaussian_filter1d(x, sigma=sigma)  # Adjust sigma for smoothness

                    is_test = groups_df.loc[lgnd]["is_test"].mean()  # Average of df1 subgroups
                    
                    test_train_label = ", test" if is_test == 1 else ", train"
                    marker_style = styles[j % len(styles)]
                    axes[j].plot(100*np.abs(x_smooth-x0_smooth)/x0_smooth, y.values, "--", styles[i], linewidth=1, markersize=3, label=f"{lgnd+test_train_label}")
                    axes[j].set_ylim([0, 8.7])
                    axes[j].tick_params(axis='both', labelsize=fs) 
                    axes[j].set_title(column, fontsize=fs)    
                    if j==0:
                        axes[j].set_ylabel('Tank Height [m]', fontsize=fs)
                    else: 
                        axes[j].set_yticks([])
                    axes[j].set_xlabel("Relative Error [%]", fontsize=fs-2)
                    axes[j].grid(True, axis = "x")
                    axes[j].set_xlim([0, 200])
                    # axes[j].set_xscale("log")
                    # axes[j].xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.0f}"))
            plt.tight_layout()
            plt.legend(fontsize=fs)
            os.makedirs(os.path.join(dir_models, group_plot_folder ), exist_ok=True)
            plt.savefig(os.path.join(dir_models, group_plot_folder,sample_name+"_relativeE.png"))
            print(os.path.join(dir_models, group_plot_folder, sample_name+"_relativeE.png"))
            plt.close()
        
        # The code snippet provided is creating an empty list named `groups_df` in Python.
        groups_df = []
        for model_group in model_groups:
            group_df = []
            group_df_keys = []
            for j, model_name in enumerate(model_group): 
                model_dir = os.path.join(dir_models, model_name)
                config = OmegaConf.load(os.path.join(model_dir, "config.yml"))                
                file_path = os.path.join(model_dir,"predictions", sample_name + "_average.csv")#_model
                df = pd.read_csv(file_path)
                if sample_name in config["data"]["test_data_file_names"] or sample_name in config["data"]["eval_data_file_names"]:
                    df["is_test"] = 1
                else:
                    df["is_test"] = 0
                group_df.append(df)
                group_df_keys.append(j)
            group_df = pd.concat(group_df, keys=group_df_keys)
            groups_df.append(group_df)
        groups_df =  pd.concat(groups_df, keys=lgnds)
        plot_columns = ["phase-1-vof", "phase-1-x-velocity", "phase-1-y-velocity", "phase-1-z-velocity", "Pressure", "TurbulentDissipationRate","TurbulentEnergyKinetic"]
        make_height_plots(groups_df, lgnds, plot_columns=plot_columns )
        make_height_error_plots(groups_df, lgnds, plot_columns=plot_columns )

