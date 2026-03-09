
from dataclasses import dataclass
from typing import Literal, Dict, List
import argparse

@dataclass
class DataParams:
    """Parameters related to data loading and normalization."""
    dataset: Literal["mnist"]
    data_dir: str
    batch_size: int
    num_workers: int
    mean: tuple
    std: tuple
    seed: int

@dataclass
class TrainingParams:
    """Parameters related to the training loop and optimization."""
    epochs: int
    learning_rate: float
    weight_decay: float
    lr_step: int
    lr_gamma: float
    log_interval: int
    save_path: str
    regula: Literal["L1", "L2"]
    regula_coeff: float

@dataclass
class ModelParams:
    """Parameters related to model architecture."""
    model: Literal["mlp"]
    input_size: int
    num_classes: int
    hidden_sizes: List[int]
    act_func: Literal["sigmoid", "relu", "leaky_relu", "gelu", "mish"]
    dropout: float
    bn: Literal["omit", "before_act", "after_act"]

@dataclass
class Params:
    """
    Configuration container for deep learning experiments.
    """
    # CLI / Execution
    mode: Literal["train", "test", "both"]
    device: Literal["cuda", "mps", "cpu"]
    
    # Sub-configs
    data: DataParams
    training: TrainingParams
    model_cfg: ModelParams

    # Legacy fields
    split: Dict[str, int]

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        """
        Creates a Params instance from a configuration dictionary.
        """
        data_p = DataParams(
            dataset=d["dataset"],
            data_dir=d["data_dir"],
            batch_size=d["batch_size"],
            num_workers=d["num_workers"],
            mean=d["mean"],
            std=d["std"],
            seed=d["seed"]
        )
        train_p = TrainingParams(
            epochs=d["epochs"],
            learning_rate=d["learning_rate"],
            weight_decay=d["weight_decay"],
            lr_step=d["lr_step"],
            lr_gamma=d["lr_gamma"],
            log_interval=d["log_interval"],
            save_path=d["save_path"],
            regula=d["regula"],
            regula_coeff=d["regula_coeff"]
        )
        model_p = ModelParams(
            model=d["model"],
            input_size=d["input_size"],
            num_classes=d["num_classes"],
            hidden_sizes=d["hidden_sizes"],
            act_func=d["act_func"],
            dropout=d["dropout"],
            bn=d["bn"]
        )
        
        return cls(
            mode=d["mode"],
            device=d["device"],
            data=data_p,
            training=train_p,
            model_cfg=model_p,
            split=d["split"]
        )

    

def get_params() -> dict:
    """
    Parses command-line arguments and returns a configuration dictionary for the experiment.

    This function defines the hyperparameter space and experiment configuration, 
    extracting settings from CLI arguments and augmenting them with dataset-specific 
    constants.

    Returns:
        dict: A dictionary containing:
            - Execution context (mode, device, seed)
            - Model hyperparameters (hidden_sizes, act_func, dropout, bn)
            - Training parameters (epochs, lr, batch_size, weight_decay)
            - Regularization settings (regula, regula_coeff)
            - Data configurations (dataset, input_size, split, mean, std, paths, log_interval)
    """
    parser = argparse.ArgumentParser(description="Deep Learning on MNIST")

    # Execution
    parser.add_argument("--mode", choices=["train", "test", "both"], default="both")
    parser.add_argument("--model", choices=["mlp"], default="mlp")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)

    # Training
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr_step", type=int, default=5, help="Decay LR every N epochs")
    parser.add_argument("--lr_gamma", type=float, default=0.5, help="LR decay factor")
    
    # Splitting
    default_split = {"tr": 50000, "val": 10000, "test": 10000}

    # Architecture
    parser.add_argument("--hidden_sizes", type=int, nargs="+", default=[512, 256, 128])
    parser.add_argument("--act_func", choices=["sigmoid", "relu", "leaky_relu", "gelu", "mish"], default="relu")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--bn", choices=["omit", "before_act", "after_act"], default="after_act")
    
    # Regularization
    parser.add_argument("--regula", choices=["L1", "L2"], default="L2")
    parser.add_argument("--regula_coeff", type=float, default=1e-4)
    parser.add_argument("--save_path", type=str, default="best_model.pth")

    args = parser.parse_args()
    
    # dataset dependent properties
    input_size = 784 # 1 x 28 x 28
    mean, std = (0.1307,), (0.3081,)

    return {
        # CLI / Execution
        "mode":         args.mode,
        "dataset":      "mnist",
        "model":        args.model,
        "device":       args.device,
        "seed":         args.seed,
        
        # Model
        "input_size":   input_size,
        "num_classes":  10,
        "hidden_sizes": args.hidden_sizes,
        "act_func":     args.act_func,
        "dropout":      args.dropout,
        "bn":           args.bn,

        # Training
        "epochs":        args.epochs,
        "batch_size":    args.batch_size,
        "learning_rate": args.lr,
        "weight_decay":  1e-4,        
        "lr_step":       args.lr_step,
        "lr_gamma":      args.lr_gamma,        
        "regula":       args.regula,
        "regula_coeff": args.regula_coeff,
        "split":        default_split,

        # Data & Misc
        "data_dir":     "./data",
        "save_path":    args.save_path,
        "log_interval": 100,
        "num_workers":  2,
        "mean":         mean,
        "std":          std,
    }