import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from models.MLP import MLP


from typing import Tuple
from parameters import Params, DataParams, TrainingParams


def get_transforms(data_params: DataParams) -> transforms.Compose:
    """
    Returns the transformation pipeline for the dataset.

    Args:
        data_params (DataParams): Data related configuration.

    Returns:
        transforms.Compose: A composition of image transformations.
    """
    mean, std = data_params.mean, data_params.std

    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def get_loaders(data_params: DataParams) -> Tuple[DataLoader, DataLoader]:
    """
    Prepares training and validation DataLoaders.

    Args:
        data_params (DataParams): Data related configuration.

    Returns:
        Tuple[DataLoader, DataLoader]: Returns (train_loader, val_loader).
    """
    train_tf = get_transforms(data_params)

    # Load the full 60k training set
    full_train_ds = datasets.MNIST(data_params.data_dir, train=True, download=True, transform=train_tf)
    
    # Split 60k into 50k Train / 10k Val
    train_ds, val_ds = random_split(full_train_ds, [50000, 10000], 
                                    generator=torch.Generator().manual_seed(data_params.seed))
    
    train_loader = DataLoader(train_ds, batch_size=data_params.batch_size, 
                              shuffle=True, num_workers=data_params.num_workers)
    val_loader = DataLoader(val_ds, batch_size=data_params.batch_size, 
                              shuffle=False, num_workers=data_params.num_workers)

    return train_loader, val_loader

def train_one_epoch(model: MLP, loader: DataLoader, optimizer: torch.optim.Adam, 
                    criterion: nn.CrossEntropyLoss, device: torch.device, 
                    train_cfg: TrainingParams) -> Tuple[float,float]:
    """
    Trains the model for one epoch.

    Args:
        model (MLP): The neural network model.
        loader (DataLoader): DataLoader for the training set.
        optimizer (torch.optim.Adam): Optimizer for updating weights.
        criterion (nn.CrossEntropyLoss): Loss function.
        device (torch.device): Device to run the training on.
        train_cfg (TrainingParams): Training configuration for regularization.

    Returns:
        Tuple[float, float]: Average loss and accuracy for the epoch.
    """
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        
        # Apply L1 regularization manually if selected
        if train_cfg.regula == "L1":
            reg_loss = 0.0
            for name, param in model.named_parameters():
                if "bias" not in name:
                    reg_loss += param.abs().sum()
            loss = loss + train_cfg.regula_coeff * reg_loss
        
        loss.backward()
        optimizer.step()

        total_loss  += loss.detach().item() * imgs.size(0)
        correct     += out.argmax(1).eq(labels).sum().item()
        n           += imgs.size(0)

        if (batch_idx + 1) % train_cfg.log_interval == 0:
            print  (f"  [{batch_idx+1}/{len(loader)}] "
                    f"loss: {total_loss/n:.4f}  acc: {correct/n:.4f}")

    return total_loss / n, correct / n

def validate(model: MLP, loader: DataLoader, criterion: nn.CrossEntropyLoss, device: torch.device) -> Tuple[float,float]:
    """
    Evaluates the model on a validation set.
    """
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            
            out = model(imgs)
            loss = criterion(out, labels)
            total_loss  += loss.detach().item() * imgs.size(0)
            correct     += out.argmax(1).eq(labels).sum().item()
            n           += imgs.size(0)
    
    return total_loss / n, correct / n

def run_training(model: MLP, params: Params, device: torch.device) -> None:
    """
    Orchestrates the full training process using sub-dataclasses.

    Args:
        model (MLP): The neural network model to train.
        params (Params): Global configuration containing sub-configs.
        device (torch.device): Device to run the training on.
    """
    data_cfg = params.data
    train_cfg = params.training

    train_loader, val_loader = get_loaders(data_cfg)
    criterion = nn.CrossEntropyLoss()
    if train_cfg.regula == "L2":
        optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.regula_coeff)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)
    
    schedular = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=train_cfg.lr_step, gamma=train_cfg.lr_gamma
    )

    best_acc = 0.0
    best_weights = None

    for epoch in range(1, train_cfg.epochs + 1):
        print(f"\nEpoch {epoch}/{train_cfg.epochs}")
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer,
                                          criterion, device, train_cfg)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        schedular.step()

        print(f"    Train loss: {tr_loss:.4f}   acc: {tr_acc:.4f}")
        print(f"    Val   loss: {val_loss:.4f}  acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc     = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, train_cfg.save_path)
            print(f"    Saved best model (val_acc={best_acc:.4f})")

    model.load_state_dict(best_weights)
    print(f"\nTraining done. Best val accuracy: {best_acc:.4f}")