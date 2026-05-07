import sys
import numpy as np
import matplotlib.pyplot as plt
import scipy, scipy.io
import torch.nn as nn                     # neural networks
import wandb

from scipy.interpolate import griddata
import torch
from torch.utils.data import DataLoader, random_split
from matplotlib.gridspec import GridSpec

sys.path.insert(0, "../")
from src import data

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

def Convection1D_IC_BC_internal(n_ic = 200, n_bc = 100, n_internal=1000, batch_size=1, plot = False) :
    #Sample IC, BC and internal points for 1D convection equation  u_t + beta*u_x = 0
    # There are two coordinates x:[0, 2*pi] and t:[0, 1]
    # beta is kinematic viscoscsity

    #creating training input
    xt_internal = np.random.rand(n_internal,2)
    xt_internal[:,0] = 2*np.pi*xt_internal[:,0]
    
    xt_ic = 2*np.pi*np.random.rand(n_ic, 1)
    xt_ic = np.hstack((xt_ic, np.zeros_like(xt_ic)))

    t_bc = np.random.rand(n_bc//2,1)
    xt_bc_bottom = np.hstack((np.zeros_like(t_bc), t_bc))
    xt_bc_top = np.hstack((2*np.pi+np.zeros_like(t_bc), t_bc))

    #creating training output
    # u_internal = np.zeros((n_internal ,1))
    u_ic = np.sin(xt_ic[:, [0]]) # u_ini = -sin(pi*x_ini)
    # u_bc = np.zeros((n_ic//2, 1))               # u_bnd = 0
    #now let us evaluate using the l-bfgs-b algorithm
    # x_train = np.asarray(np.vstack((xt_ini,xt_bnd)))
    # u_train = np.asarray(np.vstack((u_ini,u_bnd)))
    
    if plot:
        print(xt_ic.shape, xt_bc_top.shape, xt_internal.shape)
        plt.figure(figsize=(3, 3))
        points = xt_internal
        plt.scatter(points[:,1], points[:,0], s=1, label='Internal')

        points = xt_ic
        c_points = u_ic
        plt.scatter(points[:,1], points[:,0], s=10, c=c_points, label='IC')

        points = xt_bc_bottom
        plt.scatter(points[:,1], points[:,0], s=10, c='k', label='BC_bottom')

        points = xt_bc_top
        plt.scatter(points[:,1], points[:,0], s=10, c='r', label='BC_top')

        plt.legend()
        plt.xlabel('t')
        plt.ylabel('x')
        plt.show()
        
        
        inputs = torch.tensor(inputs, dtype=torch.float32).to(device)
    
    inputs = torch.tensor(np.vstack((xt_ic, xt_bc_bottom, xt_bc_top)), dtype=torch.float32).to(device)
    targets = torch.tensor(targets, dtype=torch.float32).to(device)
    inputs_coll = torch.tensor(inputs_coll, dtype=torch.float32).to(device)
    dataset_loader = data.load.TripleArrayDataset(inputs, targets, inputs_coll)
        
    dataset_loader = DataLoader(dataset_loader, batch_size=batch_size, shuffle=True)
    return xt_ic, u_ic, xt_bc_bottom, xt_bc_top, xt_internal

class Burger1D(nn.Module):
    def __init__(self, ):
        super().__init__()        
        self.nu = torch.Tensor([0.01/torch.pi]).to(device) # mu= 0.001003 >> nu = 0.001003/998.2
        self.test_loss = self.train_loss
        
    def ICBC_internal(self, n_ic = 200, n_bc = 100, n_internal=1000, batch_size=1, plot = False):
        nu= self.nu                                       # kinematic viscoscity
        #creating training input
        xt_internal=np.random.rand(n_internal,2)             # t_eqn = 0 to 1
        xt_internal[...,0]=2*xt_internal[...,0]-1            # x_eqn -1 to 1
        xt_ic=2*np.random.rand(n_ic,2)-1                     # x_ini -1 to 1
        xt_ic[...,1]=0                                       # t_ini=0
        xt_bc= np.random.rand(n_bc,2)                      # t_bnd 0 to 1
        xt_bc[...,0]=2*np.round(xt_bc[...,0])-1              # x_bnd = -1 or +1

        #creating training output
        u_internal=np.zeros((n_internal,1))                  # u_eqn=0
        u_ic = np.sin(-np.pi * xt_ic[..., 0, np.newaxis])    # u_ini = -sin(pi*x_ini)
        u_bc = np.zeros((n_bc, 1))                        # u_bnd = 0
        
        if plot:
            plt.figure(figsize=(3, 3))
            points = xt_internal
            plt.scatter(points[:,1], points[:,0], s=1, label='Internal')

            points = xt_ic
            c_points = u_ic
            plt.scatter(points[:,1], points[:,0], s=10, c=c_points, label='IC')

            points = xt_bc
            c_points = u_bc
            plt.scatter(points[:,1], points[:,0], s=10, c=c_points, label='BC')

            plt.legend()
            plt.xlabel('t')
            plt.ylabel('x')
            plt.show()    
        inputs = torch.tensor(np.vstack((xt_ic, xt_bc)), dtype=torch.float32).to(device)
        targets = torch.tensor(np.vstack((u_ic, u_bc)), dtype=torch.float32).to(device)
        inputs_coll = torch.tensor(xt_internal, dtype=torch.float32).to(device)
        
        print("train data shape: ", inputs.shape, targets.shape, inputs_coll.shape)

        train_loader = data.load.TripleArrayDataset(inputs, targets, inputs_coll)
        train_loader = DataLoader(train_loader, batch_size=batch_size, shuffle=True)
        return train_loader

    def solution(self, N_test= 10000, batch_size=1, plot = False):
        def Burgers_odes(u,t,kappa,nu):
            uhat = np.fft.fft(u)
            d_uhat = (1j)*kappa*uhat
            dd_uhat = -np.power(kappa,2)*uhat
            d_u = np.fft.ifft(d_uhat)
            dd_u = np.fft.ifft(dd_uhat)
            du_dt = -u * d_u + nu*dd_u
            return du_dt.real

        nu= self.nu.detach().cpu().numpy()
        L = 2
        dx = 0.005
        Nx = int(L/dx)
        x = np.linspace(-L/2, L/2, Nx)
        
        dt = 0.01
        Nt = int(1/dt)
        t = np.linspace(0, 1, Nt)
        u0 = -np.sin(np.pi*x)
        kappa = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
        # U = scipy.integrate.RK45(burg_system, u0, t, args=(k, nu,), mxstep=5000).T
        U = scipy.integrate.odeint(Burgers_odes, u0, t, args=(kappa, nu,)).T
        T, X = np.meshgrid(t, x)
        if plot:
            fig = plt.figure(figsize=(10,5))
            gs = GridSpec(2, 5)
            plt.subplot(gs[0, :])
            plt.pcolormesh(T, X, U )
            plt.xlabel('t')
            plt.ylabel('x')
            cbar = plt.colorbar(pad=0.05, aspect=10)
            cbar.set_label('u(t,x)')
            cbar.mappable.set_clim(-1, 1)
            for i, j in enumerate(np.floor([0, Nt/4, Nt/2, 3*Nt/4, Nt-1])):
                j=int(j)
                plt.subplot(gs[1, i]) 
                # j = int(i*Nt/4)
                # print(j)
                plt.plot(x, U[:, j])
                # plt.plot(xx, Exact[j,:])
                plt.title('t={}'.format(str(t[j])[0:4]))
                plt.xlabel('x')
                plt.axis([-1, 1, -1, 1])
                if j==0:
                    plt.ylabel('u(t,x)')
            plt.tight_layout()
            # plt.savefig('./data/{}.jpg'.format(dname))
            plt.show()    

        xt = np.hstack((X.flatten().reshape(-1,1), T.flatten().reshape(-1,1)))
        u = U.flatten().reshape(-1,1)
        
        idx = np.random.choice(u.shape[0], N_test , replace=True)
        idx.sort() 
        
        inputs = torch.tensor(xt[idx, :], dtype=torch.float32).to(device)
        targets = torch.tensor(u[idx, :], dtype=torch.float32).to(device)
        print("test data shape: ", inputs.shape)
        test_loader = data.load.TripleArrayDataset(inputs, targets, inputs)
        test_loader = DataLoader(test_loader, batch_size=batch_size, shuffle=True)
        return test_loader
        
    def compute_derivative(self, y, x):
        """
        Helper method to compute the gradient of y with respect to x.
        Returns the derivative of y w.r.t. x.
        """
        return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), retain_graph=True, create_graph=True)[0]

    def gradient_layer(self, x, u):
            du_dX = self.compute_derivative(u, x)
            u_x, u_t = du_dX[:,[0]], du_dX[:,[1]]
            du_x_dX = self.compute_derivative(du_dX, x)
            u_xx, u_xt = du_x_dX[:,[0]], du_x_dX[:,[1]]
            # PDE
            f = u_t + u*u_x - self.nu*(u_xx) #x[:,2].reshape(-1,1)
            return f
    
    def train_loss(self, batch_coll, model):
        batch_coll.requires_grad = True
        outputs = model(batch_coll)
        f = self.gradient_layer(batch_coll, outputs)
        loss_PDEs = model.loss_criterion(f, torch.zeros_like(f))
        return loss_PDEs        

    def log(self, model, epoch,  loss, loss_exact, loss_pdes, config_file, state = "train", save_dir=None):
        num_epochs = config_file.train.epochs
        if epoch%10==0:
            if state=="train":
                print(f"Epoch {epoch}/{num_epochs}, Train Loss: {loss:.4f} , Exact: {loss_exact:.4f}, PDEs: {loss_pdes.mean().item():.4f}")
            elif state=="test":
                print(f"\t Test Loss: {loss:.4f},  Exact: {loss_exact:.4f}, PDEs: {loss_pdes.mean():.4f}\n")
                if epoch%200==0:
                    self.plot_PDEs_error(model, epoch)
            
    def plot_PDEs_error(self, model, epoch):
        t_flat = np.linspace(0, 1, 200)
        x_flat = np.linspace(-1, 1, 200)
        t, x = np.meshgrid(t_flat, x_flat)
        xt = np.stack([x.flatten(), t.flatten()], axis=-1)
        xt = torch.from_numpy(xt).to(device)
        xt.requires_grad = True
        u_pred = model(xt)
        error_PDEs = self.gradient_layer( xt, u_pred)
        u_pred = u_pred.reshape(t.shape)
        error_PDEs = error_PDEs.reshape(t.shape)

        # Increase width (14) relative to height (5) for a side-by-side view
        fig = plt.figure(figsize=(15, 5))
        gs = GridSpec(1, 2, wspace=0.3) # 1 row, 2 columns

        # --- Left Plot: u(t,x) Prediction ---
        ax1 = fig.add_subplot(gs[0, 0])
        im1 = ax1.pcolormesh(t, x, u_pred.detach().cpu().numpy())
        ax1.set_xlabel('t')
        ax1.set_ylabel('x')
        ax1.set_title('Prediction $u(t,x)$')
        cbar1 = plt.colorbar(im1, ax=ax1, pad=0.05, aspect=20)
        cbar1.set_label('u(x,t)')

        # --- Right Plot: PDE Residual ---
        ax2 = fig.add_subplot(gs[0, 1])
        im2 = ax2.pcolormesh(t, x, np.abs(error_PDEs.detach().cpu().numpy()))
        ax2.set_xlabel('t')
        ax2.set_ylabel('x')
        ax2.set_title('Absolute PDE Residual')
        cbar2 = plt.colorbar(im2, ax=ax2, pad=0.05, aspect=20)
        cbar2.set_label('abs PDE Residual')
        plt.suptitle(f"Iteration {epoch}")
        plt.draw()
        plt.pause(1)
        plt.close()