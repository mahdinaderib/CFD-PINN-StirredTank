import torch
from ..models import mlp

def load_model(cfg, model_path, device="cpu"):

    if cfg.model.type=="MLP":
        model = getattr(mlp, cfg.model.type)(cfg.model.in_features, cfg.model.hidden_features,
                cfg.model.hidden_layers, cfg.model.out_features,
                cfg.model.outermost_linear, feature_map = cfg.model.fourier_feature,
                activation_type = cfg.model.activation)

    model.to(device)

    try:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))#
    except:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'))['model_state_dict'])#

    print(f"\n Model has been loaded! \n")
    return model


