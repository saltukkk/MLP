import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train import get_transforms
from parameters import Params
from models.MLP import MLP

@torch.no_grad()
def run_test(model: MLP, params: Params, device: torch.device) -> None:
    """Evaluate the saved checkpoint on the MNIST test split.

    This function builds the test DataLoader, restores model weights from
    ``params.training.save_path``, computes overall accuracy, and prints
    per-class accuracies.

    Args:
        model: Model instance to evaluate.
        params: Full experiment configuration.
        device: Target device for inference.
    """
    tf = get_transforms(params.data)

    test_ds = datasets.MNIST(params.data.data_dir, train=False, download=True, transform=tf)

    loader = DataLoader(test_ds, batch_size=params.data.batch_size,
                        shuffle=False, num_workers=params.data.num_workers)

    model.load_state_dict(torch.load(params.training.save_path, map_location=device))
    model.eval()

    correct, n = 0, 0
    class_correct = [0] * params.model_cfg.num_classes
    class_total = [0] * params.model_cfg.num_classes

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(1)
        correct += preds.eq(labels).sum().item()
        n       += imgs.size(0)
        for p, t in zip(preds, labels):
            idx = t.item()
            class_correct[idx] += (p == t).item()
            class_total[idx] += 1
    
    print(f"\n=== Test Results ===")
    print(f"Overall accuracy: {correct/n:.4f} ({correct}/{n})\n")
    for i in range(params.model_cfg.num_classes):
        acc = class_correct[i] / class_total[i]
        print(f"  Class {i}: {acc:.4f}  ({class_correct[i]}/{class_total[i]})")
        