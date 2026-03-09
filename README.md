# MLP Architecture for Handwritten Digit Classification

A configurable PyTorch MLP training and experiment pipeline on MNIST.

## Features

- Config-driven MLP architecture (`hidden_sizes`, activation, batch norm placement, dropout)
- Training with validation checkpointing
- Test-time evaluation with per-class accuracy
- Reproducible experiment orchestration via external runner (`experiments/run_experiments.py`)
- Structured outputs for reporting and plotting (`runs.csv`, `epochs.csv`, `summary.json`)

## Project Structure

- `main.py`: entrypoint for train/test runs
- `parameters.py`: CLI and typed configuration dataclasses
- `models/MLP.py`: model definitions
- `train.py`: training loop and validation
- `test.py`: test evaluation
- `experiments/run_experiments.py`: staged experiment pipeline
- `experiments/plot_results.py`: training/validation curve plotting
- `scripts/run_experiments.ps1`: Windows experiment launcher
- `scripts/run_experiments.sh`: Linux/macOS experiment launcher

## Setup

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## Basic Usage

### Train + test

```bash
python main.py --mode both --device cpu --epochs 10
```

### Train only

```bash
python main.py --mode train --device cpu --epochs 10
```

### Test only

```bash
python main.py --mode test --device cpu
```

## Run Experiment Pipeline

### Windows

```powershell
.\scripts\run_experiments.ps1 -PythonExe ".\venv\Scripts\python.exe" -Device cpu -Epochs 10
```

### Direct runner

```bash
python experiments/run_experiments.py --device cpu --epochs 10
```

## Plot Curves

Use a `run_id` from `results/experiments/runs.csv`:

```bash
python experiments/plot_results.py --run-id <RUN_ID>
```

## Outputs

Experiment outputs are written to:

- `results/experiments/runs.csv`
- `results/experiments/epochs.csv`
- `results/experiments/class_metrics.csv`
- `results/experiments/runs.jsonl`
- `results/experiments/summary.json`
- `results/experiments/raw/*.log`

## Notes

- Hyperparameter tuning uses train/validation metrics.
- Test-set metrics are reported in the final confirmation stage to avoid test leakage.
