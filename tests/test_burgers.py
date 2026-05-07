import os
import sys
from scipy.interpolate import griddata
import unittest
import torch

try:
    # Try importing as a package (useful if running from project root)
    from tests.burgers1d_pde import Burger1D
    print("Imported Burger1D from 'tests' package.")
except (ImportError, ModuleNotFoundError):
    try:
        # Fallback to local import (useful if you're inside the tests folder)
        from burgers1d_pde import Burger1D
        print("Imported Burger1D from local directory.")
    except (ImportError, ModuleNotFoundError) as e:
        print(f"Failed to import Burger1D: {e}")
        # Optionally, check the current working directory to debug
        print(f"Current Directory: {os.getcwd()}")


sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, "../")
from src import models
from src.models.mlp import MLP

from omegaconf import OmegaConf

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

class Test_Burgers1D_mlp(unittest.TestCase):
    def test_mlp(self):

        cfg = OmegaConf.create({"project_name": "test_Burger", "job_name" : 'alternatingmin_from200',
                                "wandb_mode":"disabled",# disabled/online
                "model": {"type":"MLP", 
                          "training_constraints":{"Burgers":True}, 
                        "activation" : "tanh",
                        "fourier_feature": True,
                        "outermost_linear": True,
                        "in_features" : 2,
                        "hidden_features": 10 ,
                        "hidden_layers": 5,
                        "out_features": 1,
                        "save_dir": "./"
                        },
                "train": {"seed": 0, "epochs": 500, "batch_size":500, "save": True, "save_per" : 100, "lr":1e-3, "lr_scheduler":{"step_size":1000, "gamma":0.5}},
                "data": {"N_train": 2000, "N_coll" : 10000, "N_test": 10000}
                        })
       
        pde = Burger1D()
        train_loader = pde.ICBC_internal(n_ic=cfg.data.N_train//2,  n_bc=cfg.data.N_train//2, n_internal=cfg.data.N_coll, batch_size=cfg.train.batch_size, plot=False)
        test_loader = pde.solution(N_test= cfg.data.N_test, batch_size=cfg.train.batch_size, plot = False)
        
        model = MLP(cfg.model.in_features, cfg.model.hidden_features,
            cfg.model.hidden_layers, cfg.model.out_features,
            cfg.model.outermost_linear, feature_map = cfg.model.fourier_feature,
            activation_type = cfg.model.activation)
        model.to(device)
        print(model)
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total Parameters: {total_params}")
        
        test_loss, test_loss_exact, test_loss_pdes = models.train.train_function(model, train_loader, test_loader, pde = pde, config_file = cfg, save_dir="")

        print(f"Test Loss: {test_loss:.4f}, Exact: {test_loss_exact:.4f}, PDEs: {test_loss_pdes.mean():.4f}")
        self.assertLess(test_loss, 0.1, f"FAILED: Final training loss is too high: {test_loss:.4f}")
        if test_loss < 0.001:
            print(f"PERFECT: Performance is exceptional (Loss: {test_loss:.4f})")
        elif test_loss < 0.01:
            print(f"GOOD: Performance is solid (Loss: {test_loss:.4f})")
        else:
            print(f"PASS (NEEDS WORK): Loss is acceptable but needs further training (Loss: {test_loss:.4f})")        
                        
if __name__ == '__main__':
    unittest.main()
