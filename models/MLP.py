import torch.nn as nn
import torch
from parameters import ModelParams


def _get_activation(act_func: str) -> nn.Module:
    """Return the activation module for a configured activation name."""
    if act_func == "relu":
        return nn.ReLU()
    if act_func == "sigmoid":
        return nn.Sigmoid()
    if act_func == "leaky_relu":
        return nn.LeakyReLU()
    if act_func == "gelu":
        return nn.GELU()
    if act_func == "mish":
        return nn.Mish()
    raise ValueError(f"Unsupported activation function: {act_func}")


class MLP(nn.Module):
    def __init__(self, model_cfg: ModelParams) -> None:
        """Initialize an MLP directly from model configuration.

        Args:
            model_cfg: Model configuration object containing architecture options.
        """
        super().__init__()
        input_size = model_cfg.input_size
        hidden_sizes = model_cfg.hidden_sizes
        num_classes = model_cfg.num_classes
        dropout = model_cfg.dropout

        layers = []
        in_dim = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))

            # batch normalization and activation function selection
            if model_cfg.bn == "before_act":
                layers.append(nn.BatchNorm1d(h))
                layers.append(_get_activation(model_cfg.act_func))
            elif model_cfg.bn == "after_act":
                layers.append(_get_activation(model_cfg.act_func))
                layers.append(nn.BatchNorm1d(h))
            else:
                layers.append(_get_activation(model_cfg.act_func))

            if dropout >= 0:
                layers.append(nn.Dropout(dropout))

            in_dim = h

        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass after flattening input tensors per batch item.

        Args:
            x: Input tensor of shape (batch_size, ...).

        Returns:
            Class logits of shape (batch_size, num_classes).
        """
        x = x.view(x.size(0), -1)
        return self.net(x)
    