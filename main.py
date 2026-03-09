# set seeed
# build model
# main

import torch
import random
import ssl
import numpy as np

# import paramters.py
# import model/MLP
# import train.py
# import test.py
from models.MLP import MLP
from train import run_training
from test import run_test
from parameters import get_params, Params, ModelParams, TrainingParams, DataParams

ssl._create_default_https_context = ssl._create_unverified_context

def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducible experiments across Python, NumPy, and PyTorch.

    This function seeds:
    - Python's `random` module
    - NumPy RNG
    - PyTorch CPU RNG
    - PyTorch CUDA RNG (current GPU)

    It also configures cuDNN for deterministic behavior by disabling benchmark mode.

    Args:
        seed (int): Non-negative integer seed used to initialize all random number
            generators for reproducible results.

    Returns:
        None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(params: ModelParams) -> MLP:
    """
    Takes command line parameters and 
    returns a MLP model instance based on configuration parameters

    Args:
        params (dict): Configuration dictionary containing at least:
            - "model" (str): Model name (currently supports "mlp").
            - "dataset" (str): Dataset name (read for compatibility/extension).
            - "num_classes" (int): Number of output classes.
            - "input_size" (int): Flattened input feature size for MLP.
            - "hidden_sizes" (int): Hidden layer size for MLP.
            - "dropout" (float): Dropout probability for MLP.

    Returns:
        torch.nn.Module: Initialized model object.

    Raises:
        ValueError: If `params.model` is not a supported model name.
    """
    model_name = params.model
    nc = params.num_classes

    # assume model name is MLP
    # assume dataset name is mnist
    # mnist has 2 channels, 2 x 28 x 28
    if model_name == "mlp":
        return MLP(params)
    else:
        raise ValueError(f"Unkown model: {model_name}")
    

def main():
    raw = get_params()
    # validate the types of parameters
    params = Params.from_dict(raw)
    model_cfg = params.model_cfg
    data_cfg = params.data
    train_cfg = params.training

    set_seed(data_cfg.seed)
    print(f"Seed set to: {data_cfg.seed}")
    print(f"Dataset: {data_cfg.dataset}  |  Model: {model_cfg.model}")

    device = torch.device(
        params.device if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Using device: {device}")

    model = build_model(model_cfg).to(device)
    print(model)

    if params.mode in ("train", "both"):
        run_training(model, params, device)

    if params.mode in ("test", "both"):
        run_test(model, params, device)

if __name__ == "__main__":
    main()