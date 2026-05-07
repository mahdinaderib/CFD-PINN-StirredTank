"""
Project: CFD-PINN-StirredTank
Module: src.models.mlp

Description:
Defines base MLP model architecture + feature map

Reference:
"Accelerated and data-efficient flow prediction in stirred tanks via physics-informed learning"
Authors: Mahdi Naderibeni, Liang Wu, David M.J. Tax

Author: M.Naderibeni
Created: 04 May 2026
"""



import os
import torch
import torch.nn as nn
import wandb
device = "cuda" if torch.cuda.is_available() else "cpu"

class fourier_feature(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.Bs = torch.randn(in_features, out_features//2)
        self.register_parameter(name='B', param=nn.Parameter(self.Bs, 
                                                             requires_grad=True))
    def forward(self, x):
        xB = torch.matmul(x, self.B)
        x = torch.cat([torch.sin(xB), torch.cos(xB)], dim=-1)
        return x

class Linear_Layer(nn.Module):
    def __init__(self, in_features, out_features , activation=None):
        super().__init__()
        self.in_features = in_features
        self.activation = activation
        self.linear = nn.Linear(in_features, out_features)        
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            nn.init.xavier_normal_(self.linear.weight.data, gain=1.0)
            nn.init.zeros_(self.linear.bias.data)
    def forward(self, input):
        if self.activation:
            return self.activation(self.linear(input))
        else:
            return self.linear(input)

class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, hidden_layers, 
                 out_features, outermost_linear = False, 
                 feature_map=None, activation_type = None, **kwargs):
        super().__init__()
        self.loss_criterion = torch.nn.MSELoss(reduction ='mean')
        if activation_type == "tanh":
            self.activation = nn.Tanh()
            print("MLP with nn.Tanh() non-linearity!")
        elif activation_type == "sine":
            self.activation = torch.sin
            print("MLP with torch.sin non-linearity!")
        else :
            print("MLP with no non-linearity!")
       
        self.net = []
        if feature_map:
            print("Fourier feature map is enabled!")
            self.net.append(fourier_feature(in_features, hidden_features))
            self.net.append(Linear_Layer(hidden_features, hidden_features, 
                                         activation = self.activation))  
        else:  
            self.net.append(Linear_Layer(in_features, hidden_features, 
                                         activation = self.activation))

        for i in range(hidden_layers):
            self.net.append(Linear_Layer(hidden_features, hidden_features, 
                                         activation = self.activation))

        if outermost_linear:
            self.net.append(Linear_Layer(hidden_features, out_features))
        else:
            self.net.append(Linear_Layer(hidden_features, out_features, 
                                         activation = self.activation))
        
        self.net = nn.Sequential(*self.net)
    
    def forward(self, coords):
        coords.requires_grad_(True)
        output = self.net(coords.float())
        return output    

    def train_func(self, train_dataloader, test_dataloader, config_file = None, save_dir=None):

        optimizer = torch.optim.Adam(self.parameters())
        num_epochs = config_file.train.epochs
        for epoch in range(num_epochs):
            self.train()
            train_loss = 0.0
            for batch_inputs, batch_targets, _ in train_dataloader:
                optimizer.zero_grad()
                outputs = self(batch_inputs)
                loss = self.loss_criterion(outputs, batch_targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * batch_inputs.size(0)    
            train_loss /= len(train_dataloader.dataset)
            
            if epoch%10==0:
                self.eval()
                test_loss = 0.0
                with torch.no_grad():
                    for batch_inputs, batch_targets , _ in test_dataloader:
                        outputs = self(batch_inputs)
                        loss = self.loss_criterion(outputs, batch_targets)
                        test_loss += loss.item() * batch_inputs.size(0)    
                test_loss /= len(test_dataloader.dataset)
                print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")
                if config_file.wandb_mode=='online':
                    wandb.log({'epoch': epoch+1, 'train_loss': train_loss, 'test_loss': test_loss})                

            else:
                print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}")            
                if config_file.wandb_mode=='online':
                    wandb.log({'epoch': epoch+1, 'train_loss': train_loss})

            if config_file.train.save:
                if not epoch % config_file.train.save_per:
                    epoch_dir = os.path.join(save_dir,"{}_it".format(epoch))
                    if not os.path.exists(epoch_dir):
                        os.makedirs(epoch_dir)
                    torch.save({'epoch': epoch,
                            'model_state_dict': self.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'train_loss': train_loss, 
                            'test_loss': test_loss}, 
                            os.path.join(epoch_dir, 'model_it{}.pth'.format(epoch)))
                    print(" model saved at epoch: ", epoch)
                    # overall_loss(self, config_file =config_file, dir=epoch_dir)       
