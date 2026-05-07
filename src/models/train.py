"""
Project: CFD-PINN-StirredTank
Module: src.models.train

Description:
Trains PINN models

Reference:
"Accelerated and data-efficient flow prediction in stirred tanks via physics-informed learning"
Authors: Mahdi Naderibeni, Liang Wu, David M.J. Tax

Author: M.Naderibeni
Created: 04 May 2026
"""

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"

                    
def train_function(model, train_dataloader, test_dataloader, pde, config_file, save_dir=None):  
    optimizer = torch.optim.Adam(list(model.parameters()), lr = config_file.train.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 
                                                step_size= config_file.train.lr_scheduler.step_size, 
                                                gamma=config_file.train.lr_scheduler.gamma)
    num_epochs = config_file.train.epochs
    for epoch in range(num_epochs):
        model.train()

        total_samples = 0.
        total_samples_coll = 0.
        train_loss = 0.0 
        train_loss_exact = 0.0
        train_loss_pdes = torch.zeros(1,4).to(device)
        for batch_inputs, batch_targets, batch_coll in train_dataloader:
            optimizer.zero_grad()
            outputs = model(batch_inputs)
            batch_loss_exact = model.loss_criterion(outputs, batch_targets)           
            
            if any(config_file.model.training_constraints.values()):
                batch_loss_pdes = pde.train_loss(batch_coll, model)
                batch_loss = batch_loss_exact + batch_loss_pdes.sum()
                train_loss_pdes += batch_loss_pdes * batch_coll.size(0)    
        
            else:
                batch_loss = batch_loss_exact
            batch_loss.backward()
            optimizer.step()
            train_loss += batch_loss.item() * batch_inputs.size(0)    
            train_loss_exact += batch_loss_exact.item() * batch_inputs.size(0)    
            total_samples+=batch_inputs.size(0)
            total_samples_coll+=batch_coll.size(0)
        
        scheduler.step()
        
        train_loss /= total_samples
        train_loss_exact /= total_samples
        train_loss_pdes /= total_samples_coll
        pde.log(model, epoch, train_loss, train_loss_exact,  train_loss_pdes,
                                    config_file=config_file, state = "train")        
        if epoch%10==0:
            model.eval()
            total_samples = 0.
            total_samples_coll = 0.
            test_loss = 0.0
            test_loss_exact = 0.0
            test_loss_pdes = torch.zeros(1,4).to(device)                
            # with torch.no_grad():
            for batch_inputs, batch_targets, batch_coll in test_dataloader:
                outputs = model(batch_inputs)
                batch_loss_exact = model.loss_criterion(outputs, batch_targets)
                batch_loss_pdes = pde.test_loss(batch_coll, model)                
                batch_loss = batch_loss_exact + batch_loss_pdes.sum()
                
                test_loss += batch_loss.item() * batch_inputs.size(0)    
                test_loss_exact += batch_loss_exact.item() * batch_inputs.size(0)    
                test_loss_pdes += batch_loss_pdes* batch_coll.size(0) 
                total_samples+=batch_inputs.size(0)
                total_samples_coll+=batch_coll.size(0)

            test_loss /= total_samples
            test_loss_exact /= total_samples
            test_loss_pdes /= total_samples_coll
            pde.log(model, epoch, test_loss, test_loss_exact,  test_loss_pdes,
                                    config_file=config_file, state = "test", save_dir=save_dir)

    return test_loss, test_loss_exact, test_loss_pdes