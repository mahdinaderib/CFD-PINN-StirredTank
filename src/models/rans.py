"""
Project: CFD-PINN-StirredTank
Module: pinn_rans.rans

Description:
Defines the RANS gradient layer for the model and its corresponding loss function, logging, evaluation and training algorithem

Reference:
"Accelerated and data-efficient flow prediction in stirred tanks via physics-informed learning"
Authors: Mahdi Naderibeni, Liang Wu, David M.J. Tax

Author: M.Naderibeni
Created: 04 May 2026
"""

import os
import numpy as np
import torch
import torch.nn as nn 
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
import wandb
from tqdm import tqdm
import csv
from ..data import load
device = "cuda" if torch.cuda.is_available() else "cpu"

class RANS_MRF_K_OMEGA(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.train_constraints = {k: False for k in config.model.training_constraints.keys()}        
        self.test_constraints = config.model.testing_constraints

        self.gravity = torch.tensor(config.data.gravity).to(device)
        self.nu = torch.tensor(config.data.nu).to(device) 
        self.rho = torch.tensor(config.data.rho).to(device)

        if config.data.stdize_inputs:
            self.input_mean = torch.tensor(config.data.input_mean).to(device)
            self.input_std = torch.tensor(config.data.input_std).to(device)
        else:
            self.input_mean = torch.zeros(len(config.data.input_keys) + len(config.data.parameter_keys)).to(device)
            self.input_std = torch.ones(len(config.data.input_keys) + len(config.data.parameter_keys)).to(device)
        
        if config.data.stdize_outputs:
            self.output_mean = torch.tensor(config.data.output_mean).to(device)
            self.output_std = torch.tensor(config.data.output_std).to(device)
        else:
            self.output_mean = torch.zeros(config.model.out_features).to(device)
            self.output_std = torch.ones(config.model.out_features).to(device)
                    
        self.pde_loss_weight = 0.001

    def get_grad(self, y, x, create_graph=True):
        grad = torch.autograd.grad( y, x, 
            grad_outputs=torch.ones_like(y), 
            retain_graph=True, 
            allow_unused=True,
            create_graph=create_graph)[0]
        return grad / self.input_std
    
    def gradient_layer(self, batch_inputs, batch_outputs, constraints, zone="stator"):

        X_phys = batch_inputs * self.input_std + self.input_mean
        x_c, y_c, z_c = X_phys[:, [0]], X_phys[:, [1]], X_phys[:, [2]]
        omega_val = (2 * torch.pi / 60.) * X_phys[:, [3]]
        omega_rot = torch.where(torch.tensor(zone == "rotor"), omega_val, torch.zeros_like(omega_val))

        outputs = batch_outputs * self.output_std + self.output_mean

        U, V, W, P = outputs[:, [1]], outputs[:, [2]], outputs[:, [3]], outputs[:, [8]]
        OM, K = outputs[:, [9]], outputs[:, [10]]
        # Instead of relu, use a smooth positive constraint
        K = nn.functional.softplus(K) 
        OM = torch.nn.functional.softplus(OM)        
        # OM = OM/ (0.09 * K + 1e-8)
        OM_safe = torch.clamp(OM, min=1e-4)
        Ur, Vr, Wr = U - omega_rot * z_c, V, W + omega_rot * x_c
        # SST Constants from your Screenshot
        beta_star_inf = 0.09
        a_1 = 0.31

        beta_i_inner = 0.075
        sigma_k_inner = 1.176  # TKE (Inner) Prandtl #
        sigma_om_inner = 2.0   # SDR (Inner) Prandtl #

        beta_i_outer = 0.0828
        sigma_k_outer = 1.0    # TKE (Outer) Prandtl #
        sigma_om_outer = 1.168 # SDR (Outer) Prandtl #

        clip_factor = 10.0 

        Re_t = K/(self.nu*OM+1e-8)
        R_k = 6.0
        alpha_star_0 = beta_i_inner/3
        alpha_star_inf = 1.

        # Initialize residuals
        f_U, f_V, f_W, f_CON = torch.zeros_like(U), torch.zeros_like(U), torch.zeros_like(U), torch.zeros_like(U)
        f_K, f_OM = torch.zeros_like(K), torch.zeros_like(OM)

        if constraints["Continuity"]:
            U_g, V_g, W_g = self.get_grad(U, batch_inputs), self.get_grad(V, batch_inputs), self.get_grad(W, batch_inputs)
            u_x, u_y, u_z = U_g[:,[0]], U_g[:,[1]], U_g[:,[2]]
            v_x, v_y, v_z = V_g[:,[0]], V_g[:,[1]], V_g[:,[2]]
            w_x, w_y, w_z = W_g[:,[0]], W_g[:,[1]], W_g[:,[2]]
            f_CON = u_x + v_y + w_z

        if constraints["Momentum_x"]:
            S2 = 2.0*(u_x**2 + v_y**2 + w_z**2) + (u_y+v_x)**2 + (u_z+w_x)**2 + (v_z+w_y)**2
            S = torch.sqrt(S2 + 1e-8)        
            alpha_star = alpha_star_inf*((alpha_star_0+Re_t/R_k)/(1+Re_t/R_k))## eq (4.5-14) Ansys
            r_ = torch.sqrt(x_c**2+z_c**2)
            y_ = torch.minimum(y_c, torch.minimum(r_, 1.03 - r_))
            PHI_2 = torch.max(2 * torch.sqrt(torch.relu(K)) / (0.09 * OM_safe * y_ + 1e-8), 
                            500 * self.nu / (OM_safe * y_**2 + 1e-8))
            F_2 = torch.tanh(PHI_2**2)            

            denominator = torch.max(a_1 * OM_safe, S * F_2)
            nu_t = (alpha_star * K) / (denominator + 1e-8)

            enu = self.nu + nu_t
            p_x = self.get_grad(P, batch_inputs)[:, [0]]
            diff_U = self.get_grad(enu*u_x, batch_inputs,create_graph=False)[:,[0]] + \
                        self.get_grad(enu*u_y, batch_inputs,create_graph=False)[:,[1]] +\
                        self.get_grad(enu*u_z, batch_inputs,create_graph=False)[:,[2]]
            advection = (Ur*u_x + Vr*u_y + Wr*u_z)
            rotation = omega_rot*W
            f_U = advection + rotation + (1/self.rho)*p_x - diff_U

        if constraints["Momentum_y"]:
            p_y = self.get_grad(P, batch_inputs)[:, [1]]
            diff_V = self.get_grad(enu*v_x, batch_inputs,create_graph=False)[:,[0]] \
                    + self.get_grad(enu*v_y, batch_inputs,create_graph=False)[:,[1]] \
                    + self.get_grad(enu*v_z, batch_inputs,create_graph=False)[:,[2]]
            f_V = (Ur*v_x + Vr*v_y + Wr*v_z) + (1/self.rho)*p_y - diff_V - self.gravity[1]

        if constraints["Momentum_z"]:
            p_z = self.get_grad(P, batch_inputs)[:, [2]]
            diff_W = self.get_grad(enu*w_x, batch_inputs,create_graph=False)[:,[0]] \
                    + self.get_grad(enu*w_y, batch_inputs,create_graph=False)[:,[1]] \
                    + self.get_grad(enu*w_z, batch_inputs,create_graph=False)[:,[2]]
            f_W = (Ur*w_x + Vr*w_y + Wr*w_z) - omega_rot*U + (1/self.rho)*p_z - diff_W

        if constraints["Transport_k-om"]:
            k_grad = self.get_grad(K, batch_inputs)
            k_x, k_y, k_z = k_grad[:, [0]], k_grad[:, [1]], k_grad[:, [2]]
            om_grad = self.get_grad(OM, batch_inputs)
            om_x, om_y, om_z = om_grad[:, [0]], om_grad[:, [1]], om_grad[:, [2]]

            dot_k_om = (k_x * om_x + k_y * om_y + k_z * om_z)
            CD_f1 = torch.max(
                2.0 * sigma_om_outer * (1.0 / (OM_safe + 1e-8)) * dot_k_om, 
                torch.tensor(1e-10, device=OM.device)
            )

            # 2. Compute PHI_1 (three terms)
            term1 = torch.sqrt(torch.relu(K)) / (0.09 * OM * y_ + 1e-8)
            term2 = 500.0 * self.nu / (y_**2 * OM_safe + 1e-8)
            term3 = 4.0 * sigma_om_outer * K / (CD_f1 * y_**2 + 1e-8)

            PHI_1 = torch.min(torch.maximum(term1, term2), term3)
            F1 = torch.tanh(PHI_1**4)

            # (Inner constants are k-omega, Outer are k-epsilon)
            sigma_k = F1 * sigma_k_inner + (1.0 - F1) * sigma_k_outer
            sigma_om = F1 * sigma_om_inner + (1.0 - F1) * sigma_om_outer
            beta_i = F1 * beta_i_inner + (1.0 - F1) * beta_i_outer
            alpha_i = F1 * 0.555 + (1.0 - F1) * 0.44  # Typical alpha blending

            Gk = nu_t * S2            
            Pk = torch.min(Gk, clip_factor * beta_star_inf * K * OM)

            gamma_k = self.nu + (1.0 / sigma_k) * nu_t            
            
            diff_K = (self.get_grad(gamma_k * k_x, batch_inputs,create_graph=False)[:, [0]] + 
              self.get_grad(gamma_k * k_y, batch_inputs,create_graph=False)[:, [1]] + 
              self.get_grad(gamma_k * k_z, batch_inputs, create_graph=False)[:, [2]])
    
            f_K = (Ur*k_x + Vr*k_y + Wr*k_z) - diff_K - Pk + (beta_star_inf * K * OM)

            gamma_om = self.nu + (1.0 / sigma_om) * nu_t
            diff_OM = (self.get_grad(gamma_om * om_x, batch_inputs, create_graph=False)[:, [0]] + 
                    self.get_grad(gamma_om * om_y, batch_inputs,create_graph=False)[:, [1]] + 
                    self.get_grad(gamma_om * om_z, batch_inputs,create_graph=False)[:, [2]])
            
            G_om = alpha_i * S2
            Y_om = beta_i * (OM**2)
            CD_limit = Y_om.abs() + 100.0 # Allow it to be around the same scale as Dissipation
            CD_final = (1.0 - F1) * torch.clamp(CD_f1, min=0.0, max=CD_limit.max().item())            
            convection_om = (Ur*om_x + Vr*om_y + Wr*om_z)
            f_OM = convection_om - diff_OM - G_om + Y_om - CD_final
        return f_CON, f_U, f_V, f_W, f_K, f_OM

    def loss(self, batch_coll, model, mode = "test"):
        def normalized_mse(r):
            mse = torch.mean(r**2)
            return mse/(mse.detach() + 1e-12), mse
        
        batch_stator, batch_rotor = batch_coll
        batch_stator.requires_grad = True
        batch_rotor.requires_grad = True

        if mode =="train":
            constraints = self.train_constraints
        elif mode=="test":
            constraints = self.test_constraints

        outputs = model(batch_stator)
        f_con_s, f_u_s, f_v_s, f_w_s,  f_k_s, f_om_s = self.gradient_layer(batch_stator, outputs, constraints, zone="stator")
        outputs = model(batch_rotor)
        f_con_r, f_u_r, f_v_r, f_w_r, f_k_r, f_om_r = self.gradient_layer(batch_rotor, outputs, constraints, zone="rotor")

        f_con = torch.vstack((f_con_s, f_con_r))
        f_u = torch.vstack((f_u_s, f_u_r))
        f_v = torch.vstack((f_v_s, f_v_r))
        f_w = torch.vstack((f_w_s, f_w_r))
        f_k = torch.vstack((f_k_s, f_k_r))
        f_om = torch.vstack((f_om_s, f_om_r))

        loss_con_norm, loss_con  = normalized_mse(f_con)
        loss_f_u_norm, loss_f_u  = normalized_mse(f_u)
        loss_f_v_norm, loss_f_v  = normalized_mse(f_v)
        loss_f_w_norm, loss_f_w  = normalized_mse(f_w)
        loss_f_k_norm, loss_f_k  = normalized_mse(f_k)
        loss_f_om_norm,loss_f_om = normalized_mse(f_om)
        loss_PDEs  = torch.stack([loss_con, loss_f_u, loss_f_v, loss_f_w, loss_f_k, loss_f_om ])
        loss_PDEs_norm = torch.stack([loss_con_norm, loss_f_u_norm, loss_f_v_norm, loss_f_w_norm, loss_f_k_norm, loss_f_om_norm ])
        return loss_PDEs_norm, loss_PDEs

    def log(self, model, epoch, loss, loss_exact, loss_pdes, config_file, state="train", save_dir=None):
        pde_sum = loss_pdes.sum().item()
        pde_vals = loss_pdes[0].detach().cpu().tolist() 
        
        log_msg = (f"{state.capitalize()} | Epoch {epoch}/{config_file.train.epochs}, "
                f"Loss: {loss:.4f}, Exact: {loss_exact:.4f}, PDEs: {pde_sum:.4f}\n"
                f"\tf_con: {pde_vals[0]:1.4f}, f_u: {pde_vals[1]:1.4f}, f_v: {pde_vals[2]:1.4f}, "
                f"f_w: {pde_vals[3]:1.4f}, f_k: {pde_vals[4]:1.4f}, f_om: {pde_vals[5]:1.4f}")
        print(log_msg)

        if config_file.wandb_mode == 'online':
            metrics = {
                'epoch': epoch + 1,
                f'{state}_loss': loss,
                f'{state}_loss_exact': loss_exact,
                f'{state}_loss_pdes': pde_sum,
                f'{state}_f_con': pde_vals[0], f'{state}_f_u': pde_vals[1],
                f'{state}_f_v': pde_vals[2], f'{state}_f_w': pde_vals[3],
                f'{state}_f_k': pde_vals[4], f'{state}_f_om': pde_vals[5]
            }
            wandb.log(metrics)

        train_cfg = config_file.train
        if save_dir and train_cfg.save and epoch > 10 and (epoch % train_cfg.save_per == 0):
            epoch_dir = os.path.join(save_dir, f"{epoch}_it")
            os.makedirs(epoch_dir, exist_ok=True) 
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'test_loss': loss
            }, os.path.join(epoch_dir, f'model_it{epoch}.pth'))
            
            OmegaConf.save(config_file, os.path.join(epoch_dir, "config.yml"))
            self.evaluate_model(model, config_file=config_file, dir=epoch_dir, log=False)

    def evaluate_model(self, model, config_file, dir = None, log = True):
        
        def  make_height_plots(inputs, targets, residuals, predictions, output_keys, plot_dir, file_name, is_test):
            fs=25
            inputs = inputs*self.input_std.cpu().detach().numpy()             + self.input_mean.cpu().detach().numpy() 
            targets = targets*self.output_std.cpu().detach().numpy()          + self.output_mean.cpu().detach().numpy() 
            predictions = predictions*self.output_std.cpu().detach().numpy()  + self.output_mean.cpu().detach().numpy() 
            idx_liquid = np.where(np.abs(targets[:, 0]-1)<0.02)[0]
            

            V1_target = np.sqrt(np.sum(targets[:, 1:4]**2,1))[idx_liquid]
            V1_pred = np.sqrt(np.sum(predictions[:, 1:4]**2,1))[idx_liquid]
            y = inputs[idx_liquid,1]

            sorted_indices = np.argsort(y)
            y = y[sorted_indices]
            V1_target = V1_target[sorted_indices]
            V1_pred = V1_pred[sorted_indices]

            num_bins = 500
            bins = np.linspace(y.min(), y.max(), num_bins + 1)
            bin_indices = np.digitize(y, bins)
            bin_centers = 0.5 * (bins[:-1] + bins[1:])

            save_dir = os.path.join(plot_dir, "predictions")
            if not os.path.isdir(save_dir):
                os.makedirs(save_dir)

            bins_array = bin_centers.reshape(-1,1)
            bins_array_headers = ["height"]
            for j, key in enumerate(output_keys) :
                target = np.abs(targets[idx_liquid, j][sorted_indices]) 
                pred =  np.abs(predictions[idx_liquid, j][sorted_indices])
                target_bins = [target[bin_indices == i].mean() if np.any(bin_indices == i) else np.nan for i in range(1, len(bins))]
                pred_bins = [pred[bin_indices == i].mean() if np.any(bin_indices == i) else np.nan for i in range(1, len(bins))]
                bins_array = np.hstack((bins_array, np.array(target_bins).reshape(-1,1), np.array(pred_bins).reshape(-1,1)))
                bins_array_headers.append(key+"-target")
                bins_array_headers.append(key+"-pred")

            print(bins_array.shape, np.isnan(bins_array).sum(), np.isinf(bins_array).sum())
            with open(os.path.join(save_dir, file_name + '_average.csv'), 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(bins_array_headers)
                writer.writerows(bins_array)
                print(" saved an average file: ", os.path.join(save_dir, file_name + '_average.csv'))

        MSE = torch.nn.MSELoss(reduction ='mean')
        L1 = torch.nn.L1Loss(reduction ='mean')
        data_dir = config_file.data.dir


        output_keys = list(config_file.data.output_keys)

        data_file_names = [f for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))]

        losses = []
        means= []
        for data_file_name in tqdm(data_file_names, desc="Evaluating ..."):
            stirring_rate = float(data_file_name.split('rpm')[0])
            height = float(data_file_name.split('_')[1].split('m')[0])  
            data_loader = load.from_mat_files([data_file_name], config_file,
                                                                N_data = config_file.data.N_test_per_condition, N_coll = config_file.data.N_test_per_condition)
            if data_file_name in config_file.data.test_data_file_names:
                is_test = 1
            elif data_file_name in config_file.data.eval_data_file_names:
                is_test = 2
            else:
                is_test = 0
                
            loss = 0.0 
            loss_Exact = 0.0
            loss_PDEs = 0.0
            total_samples = 0
            total_samples_coll = 0

            inputs = []
            targets = []
            residuals = []
            predictions =[ ]
            mean_targets = torch.zeros((1, len(output_keys))).to(device)
            mean_predictions = torch.zeros((1, len(output_keys))).to(device)
            for batch_inputs, batch_targets, batch_coll in data_loader:
                outputs = model(batch_inputs)
                batch_loss_exact = model.loss_criterion(outputs, batch_targets)
                batch_loss_pdes_norm, batch_loss_pdes = self.loss(batch_coll, model, mode="test")                
                batch_loss = batch_loss_exact + batch_loss_pdes_norm.sum()
                
                loss += batch_loss.detach() * batch_inputs.size(0)    
                loss_Exact += batch_loss_exact.detach()* batch_inputs.size(0)    
                loss_PDEs += batch_loss_pdes.detach()*sum(tensor.size(0) for tensor in batch_coll) 
                total_samples+=batch_inputs.size(0)
                total_samples_coll+=sum(tensor.size(0) for tensor in batch_coll)

                inputs.append(batch_inputs.cpu().detach().numpy())
                targets.append(batch_targets.cpu().detach().numpy())
                # residuals.append(batch_coll.cpu().detach().numpy())
                predictions.append(outputs.cpu().detach().numpy())


                del batch_loss, batch_loss_exact, batch_loss_pdes
                # gc.collect()
                torch.cuda.empty_cache()

            inputs = np.concatenate(inputs, axis=0)
            targets = np.concatenate(targets, axis=0)
            # residuals = np.concatenate(residuals, axis=0)
            predictions = np.concatenate(predictions, axis=0)

            loss /= total_samples
            loss_Exact /= total_samples
            loss_PDEs /= total_samples_coll

            mean_targets = np.abs(targets).mean(0)
            mean_predictions =np.abs(predictions).mean(0) 

            mean_targets = mean_targets*self.output_std.cpu().detach().numpy() + self.output_mean.cpu().detach().numpy()
            mean_predictions = mean_predictions*self.output_std.cpu().detach().numpy() + self.output_mean.cpu().detach().numpy()

            entry = [stirring_rate, height, is_test, loss.detach().cpu().numpy(), loss_Exact.detach().cpu().numpy(), loss_PDEs.sum().item()]
            entry.extend(loss_PDEs.detach().cpu().numpy().tolist())
            losses.append(entry)
            
            mean_list = [stirring_rate, height, is_test]
            mean_list.extend(mean_targets[1:4].tolist())
            mean_list.extend(mean_predictions[1:4].tolist())
            means.append(mean_list)

            if config_file.wandb_mode=='online' and log:
                wandb.log({"Stirring rate": stirring_rate, "Height":height, "Overall test loss": loss, "Overall test loss exact": loss_Exact,
                        "Overall test loss pdes": loss_PDEs.sum(), "is_test":is_test})


            make_height_plots(inputs, targets, residuals, predictions, output_keys, dir, data_file_name, is_test)
            
            # Release memory
            del inputs, targets, predictions, loss, loss_Exact, loss_PDEs
            torch.cuda.empty_cache()

        losses = np.array(losses)
        
        if dir and config_file.train.save :
            plt.savefig(os.path.join(dir, 'mse.png'))
            headers = ['stirring rate', 'liquid height', 'is_test',
                    'loss', 'loss_Exact', 'loss_PDEs', "f_con", "f_u", "f_v", "f_w", "f_k", "f_om"] #, "relativ l1 error",  "relativ l2 error"
            with open(os.path.join(dir, 'losses.csv'), 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(headers)
                writer.writerows(losses)

            # plt.savefig(os.path.join(dir, 'mse.png'))
            headers = ['stirring rate', 'liquid height', 'is_test']+["exact-"+f for f in output_keys[1:4]] + ["pred-"+f for f in output_keys[1:4]]
            with open(os.path.join(dir, 'means.csv'), 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(headers)
                writer.writerows(means)

    def train_function(self, model, train_dataloader, test_dataloader, config_file, save_dir=None):  
        optimizer = torch.optim.Adam(list(model.parameters()), lr = config_file.train.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 
                                                    step_size= config_file.train.lr_scheduler.step_size, 
                                                    gamma=config_file.train.lr_scheduler.gamma)
        num_epochs = config_file.train.epochs
        epoch0 = 0
        for epoch in range(epoch0, epoch0+num_epochs):
            model.train()

            total_samples = 0.
            total_samples_coll = 0.
            train_loss = 0.0 
            train_loss_exact = 0.0 
            train_loss_pdes = torch.zeros(1, 6).to(device)
            for batch_inputs, batch_targets, batch_coll in train_dataloader:
                optimizer.zero_grad()
                outputs = model(batch_inputs)
                batch_loss_exact = model.loss_criterion(outputs, batch_targets)           

                if any(config_file.model.training_constraints.values()):
                    batch_loss_pdes_norm, batch_loss_pdes= self.loss(batch_coll, model, "train")
                    batch_loss = batch_loss_exact + self.pde_loss_weight*batch_loss_pdes_norm.sum()
                    train_loss_pdes += batch_loss_pdes * sum(tensor.size(0) for tensor in batch_coll)    

                else:
                    batch_loss = batch_loss_exact

                batch_loss.backward()
                optimizer.step()

                train_loss += batch_loss.item() * batch_inputs.size(0)    
                train_loss_exact += batch_loss_exact.item() * batch_inputs.size(0)    
                total_samples+=batch_inputs.size(0)
                total_samples_coll+=sum(tensor.size(0) for tensor in batch_coll)
            
                torch.cuda.empty_cache()

            scheduler.step()
            
            train_loss /= total_samples
            train_loss_exact /= total_samples
            train_loss_pdes /= total_samples_coll
            self.log(model, epoch, train_loss, train_loss_exact,  train_loss_pdes,
                                        config_file=config_file, state = "train")        
 
            del train_loss, train_loss_exact, train_loss_pdes

            if epoch%10==0:
                model.eval()
                total_samples = 0.
                total_samples_coll = 0.
                test_loss = 0.0
                test_loss_exact = 0.0
                test_loss_pdes = torch.zeros(1, 6).to(device)
                for batch_inputs, batch_targets, batch_coll in test_dataloader:
                    outputs = model(batch_inputs)
                    batch_loss_exact = model.loss_criterion(outputs, batch_targets)
                    batch_loss_pdes_norm, batch_loss_pdes = self.loss(batch_coll, model, mode="test")                
                    batch_loss = batch_loss_exact + batch_loss_pdes_norm.sum()
                    
                    test_loss += batch_loss.detach() * batch_inputs.size(0)    
                    test_loss_exact += batch_loss_exact.detach()* batch_inputs.size(0)    
                    test_loss_pdes += batch_loss_pdes.detach()*sum(tensor.size(0) for tensor in batch_coll) 
                    total_samples+=batch_inputs.size(0)
                    total_samples_coll+=sum(tensor.size(0) for tensor in batch_coll)

                    del batch_loss, batch_loss_exact, batch_loss_pdes
                    # gc.collect()
                    torch.cuda.empty_cache()
                    # torch.cuda.ipc_collect()

                test_loss /= total_samples
                test_loss_exact /= total_samples
                test_loss_pdes /= total_samples_coll
                self.log(model, epoch, test_loss, test_loss_exact,  test_loss_pdes,
                                        config_file=config_file, state = "test", save_dir=save_dir)
                del test_loss, test_loss_exact, test_loss_pdes
            
            if epoch == config_file.train.implement_continuity_at_epoch:
                self.train_constraints["Continuity"] = config_file.model.training_constraints["Continuity"]
                if config_file.model.training_constraints["Continuity"]:
                    print(f"\n[INFO] Epoch {epoch}: Implementing Continuity constraint.")

            if epoch == config_file.train.implement_Momentum_at_epoch:
                self.train_constraints["Momentum_x"] = config_file.model.training_constraints["Momentum_x"]
                if config_file.model.training_constraints["Momentum_x"]: 
                    print(f"\n[INFO] Epoch {epoch}: Implementing Momentum x constraint.")    
                self.train_constraints["Momentum_y"] = config_file.model.training_constraints["Momentum_y"]
                if config_file.model.training_constraints["Momentum_y"]: 
                    print(f"\n[INFO] Epoch {epoch}: Implementing Momentum y constraint.")                    
                self.train_constraints["Momentum_z"] = config_file.model.training_constraints["Momentum_z"]
                if config_file.model.training_constraints["Momentum_z"]: 
                    print(f"\n[INFO] Epoch {epoch}: Implementing Momentum z constraint.")                    

            if epoch == config_file.train.implement_Turbulence_at_epoch:
                self.train_constraints["Transport_k-om"] = config_file.model.training_constraints["Transport_k-om"]
                if config_file.model.training_constraints["Transport_k-om"]:
                    print(f"\n[INFO] Epoch {epoch}: Implementing Turbulence (k-omega) transport constraints.")