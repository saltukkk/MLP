import argparse
import csv
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


EPOCH_RE = re.compile(r"^Epoch\s+(\d+)/(\d+)")
TRAIN_RE = re.compile(r"^\s*Train\s+loss:\s*([0-9]*\.?[0-9]+)\s+acc:\s*([0-9]*\.?[0-9]+)")
VAL_RE = re.compile(r"^\s*Val\s+loss:\s*([0-9]*\.?[0-9]+)\s+acc:\s*([0-9]*\.?[0-9]+)")
BEST_VAL_RE = re.compile(r"Best val accuracy:\s*([0-9]*\.?[0-9]+)")
TEST_RE = re.compile(r"Overall accuracy:\s*([0-9]*\.?[0-9]+)\s*\(([0-9]+)/([0-9]+)\)")
CLASS_RE = re.compile(r"Class\s+([0-9]+):\s*([0-9]*\.?[0-9]+)\s*\(([0-9]+)/([0-9]+)\)")


@dataclass(frozen=True)
class RunConfig:
    stage: str
    run_name: str
    mode: str
    model: str
    device: str
    epochs: int
    lr: float
    batch_size: int
    lr_step: int
    lr_gamma: float
    hidden_sizes: List[int]
    act_func: str
    dropout: float
    bn: str
    regula: str
    regula_coeff: float
    seed: int

    def cli_args(self, save_path: Path) -> List[str]:
        """Build CLI arguments for invoking ``main.py`` with this run config.

        Args:
            save_path (Path): Destination checkpoint path for this run.

        Returns:
            List[str]: Flat list of CLI tokens passed to subprocess execution.
        """
        return [
            "--mode",
            self.mode,
            "--model",
            self.model,
            "--device",
            self.device,
            "--epochs",
            str(self.epochs),
            "--lr",
            str(self.lr),
            "--batch_size",
            str(self.batch_size),
            "--lr_step",
            str(self.lr_step),
            "--lr_gamma",
            str(self.lr_gamma),
            "--hidden_sizes",
            *[str(v) for v in self.hidden_sizes],
            "--act_func",
            self.act_func,
            "--dropout",
            str(self.dropout),
            "--bn",
            self.bn,
            "--regula",
            self.regula,
            "--regula_coeff",
            str(self.regula_coeff),
            "--seed",
            str(self.seed),
            "--save_path",
            str(save_path),
        ]


@dataclass
class RunResult:
    run_id: str
    command: str
    return_code: int
    stage: str
    run_name: str
    mode: str
    seed: int
    started_at: str
    finished_at: str
    duration_sec: float
    best_val_acc: Optional[float]
    test_acc: Optional[float]
    test_correct: Optional[int]
    test_total: Optional[int]
    checkpoint_path: str
    raw_log_path: str
    config: Dict[str, Any]


class MainPyAPI:
    """Small API client that invokes main.py externally via subprocess."""

    def __init__(self, project_root: Path, python_exe: str, results_dir: Path) -> None:
        """Initialize API client paths and ensure output directories exist.

        Args:
            project_root (Path): Root path containing ``main.py``.
            python_exe (str): Python executable used to launch subprocess runs.
            results_dir (Path): Root directory for logs, checkpoints, and CSV outputs.
        """
        self.project_root = project_root
        self.python_exe = python_exe
        self.main_py = self.project_root / "main.py"
        self.results_dir = results_dir
        self.raw_dir = self.results_dir / "raw"
        self.checkpoint_dir = self.results_dir / "checkpoints"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def run(self, cfg: RunConfig) -> Dict[str, Any]:
        """Execute a single configured run and parse the emitted metrics.

        Args:
            cfg (RunConfig): Fully specified run configuration.

        Returns:
            Dict[str, Any]: Dictionary containing:
                - ``result``: Run metadata and summary metrics.
                - ``epochs``: Per-epoch train/validation metrics parsed from logs.
                - ``classes``: Per-class test metrics parsed from logs.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{timestamp}_{cfg.stage}_{cfg.run_name}_seed{cfg.seed}"
        checkpoint_path = self.checkpoint_dir / f"{run_id}.pth"

        cmd = [self.python_exe, str(self.main_py), *cfg.cli_args(checkpoint_path)]

        start = datetime.now(timezone.utc)
        proc = subprocess.run(
            cmd,
            cwd=str(self.project_root),
            text=True,
            capture_output=True,
            check=False,
        )
        end = datetime.now(timezone.utc)

        raw_text = proc.stdout
        if proc.stderr.strip():
            raw_text = f"{raw_text}\n\n[stderr]\n{proc.stderr}"

        raw_log_path = self.raw_dir / f"{run_id}.log"
        raw_log_path.write_text(raw_text, encoding="utf-8")

        parsed = parse_output(raw_text)
        result = RunResult(
            run_id=run_id,
            command=" ".join(cmd),
            return_code=proc.returncode,
            stage=cfg.stage,
            run_name=cfg.run_name,
            mode=cfg.mode,
            seed=cfg.seed,
            started_at=start.isoformat(),
            finished_at=end.isoformat(),
            duration_sec=(end - start).total_seconds(),
            best_val_acc=parsed["best_val_acc"],
            test_acc=parsed["test_acc"],
            test_correct=parsed["test_correct"],
            test_total=parsed["test_total"],
            checkpoint_path=str(checkpoint_path),
            raw_log_path=str(raw_log_path),
            config=asdict(cfg),
        )
        return {
            "result": result,
            "epochs": parsed["epochs"],
            "classes": parsed["classes"],
        }


def parse_output(text: str) -> Dict[str, Any]:
    """Parse stdout text from ``main.py`` into structured metrics.

    Args:
        text (str): Combined stdout/stderr text captured from a run.

    Returns:
        Dict[str, Any]: Parsed metrics including best validation score, test score,
            per-epoch rows, and per-class rows.
    """
    current_epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    pending_train: Optional[Dict[str, float]] = None

    epochs: List[Dict[str, Any]] = []
    classes: List[Dict[str, Any]] = []

    best_val_acc: Optional[float] = None
    test_acc: Optional[float] = None
    test_correct: Optional[int] = None
    test_total: Optional[int] = None

    for line in text.splitlines():
        line = line.rstrip()

        m_epoch = EPOCH_RE.search(line)
        if m_epoch:
            current_epoch = int(m_epoch.group(1))
            total_epochs = int(m_epoch.group(2))
            pending_train = None
            continue

        m_train = TRAIN_RE.search(line)
        if m_train and current_epoch is not None:
            pending_train = {
                "train_loss": float(m_train.group(1)),
                "train_acc": float(m_train.group(2)),
            }
            continue

        m_val = VAL_RE.search(line)
        if m_val and current_epoch is not None:
            row: Dict[str, Any] = {
                "epoch": current_epoch,
                "total_epochs": total_epochs,
                "val_loss": float(m_val.group(1)),
                "val_acc": float(m_val.group(2)),
            }
            if pending_train is not None:
                row.update(pending_train)
            epochs.append(row)
            pending_train = None
            continue

        m_best = BEST_VAL_RE.search(line)
        if m_best:
            best_val_acc = float(m_best.group(1))
            continue

        m_test = TEST_RE.search(line)
        if m_test:
            test_acc = float(m_test.group(1))
            test_correct = int(m_test.group(2))
            test_total = int(m_test.group(3))
            continue

        m_class = CLASS_RE.search(line)
        if m_class:
            classes.append(
                {
                    "class_idx": int(m_class.group(1)),
                    "class_acc": float(m_class.group(2)),
                    "class_correct": int(m_class.group(3)),
                    "class_total": int(m_class.group(4)),
                }
            )

    return {
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "test_correct": test_correct,
        "test_total": test_total,
        "epochs": epochs,
        "classes": classes,
    }


def append_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Append rows to a CSV file, creating header on first write.

    Args:
        path (Path): Destination CSV file path.
        rows (List[Dict[str, Any]]): Rows to append.
    """
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def append_jsonl(path: Path, payloads: List[Dict[str, Any]]) -> None:
    """Append JSON objects to a JSONL file.

    Args:
        path (Path): Destination JSONL file path.
        payloads (List[Dict[str, Any]]): Objects serialized one per line.
    """
    if not payloads:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for payload in payloads:
            f.write(json.dumps(payload) + "\n")


def best_by_val(run_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Select the best successful run by validation accuracy.

    Args:
        run_records (List[Dict[str, Any]]): Candidate run records.

    Returns:
        Dict[str, Any]: Record with maximum ``best_val_acc`` among successful runs.

    Raises:
        RuntimeError: If no successful run has a validation score.
    """
    valid = [r for r in run_records if r["best_val_acc"] is not None and r["return_code"] == 0]
    if not valid:
        raise RuntimeError("No valid runs with best_val_acc were found in stage.")
    return sorted(valid, key=lambda r: r["best_val_acc"], reverse=True)[0]


def run_stage(
    api: MainPyAPI,
    stage_name: str,
    base_cfg: RunConfig,
    variants: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Run all variants for a single tuning stage and collect outputs.

    Args:
        api (MainPyAPI): Runner that executes ``main.py`` externally.
        stage_name (str): Stage label (e.g., ``architecture`` or ``dropout``).
        base_cfg (RunConfig): Base configuration shared by variants.
        variants (List[Dict[str, Any]]): Per-run overrides applied to ``base_cfg``.

    Returns:
        Dict[str, List[Dict[str, Any]]]: Stage outputs with ``records``,
            ``epochs``, and ``classes`` collections.
    """
    records: List[Dict[str, Any]] = []
    epoch_rows: List[Dict[str, Any]] = []
    class_rows: List[Dict[str, Any]] = []

    print(f"\n[Stage] {stage_name} ({len(variants)} runs)")
    for idx, variant in enumerate(variants, start=1):
        cfg = replace(base_cfg, stage=stage_name, run_name=f"cand_{idx}", **variant)
        print(f"  - Run {idx}/{len(variants)}: {variant}")
        out = api.run(cfg)
        result: RunResult = out["result"]
        record = asdict(result)
        record.update(result.config)
        records.append(record)

        for row in out["epochs"]:
            epoch_rows.append({"run_id": result.run_id, "stage": stage_name, **row})
        for row in out["classes"]:
            class_rows.append({"run_id": result.run_id, "stage": stage_name, **row})

    return {
        "records": records,
        "epochs": epoch_rows,
        "classes": class_rows,
    }


def parse_seeds(seed_csv: str) -> List[int]:
    """Parse a comma-separated seed string into integer seed values.

    Args:
        seed_csv (str): Comma-separated seed string.

    Returns:
        List[int]: Parsed seed list with empty tokens removed.
    """
    return [int(x.strip()) for x in seed_csv.split(",") if x.strip()]


def build_baseline(args: argparse.Namespace) -> RunConfig:
    """Construct the fixed baseline configuration from CLI arguments.

    Args:
        args (argparse.Namespace): Parsed runner arguments.

    Returns:
        RunConfig: Baseline run configuration used as the fixed anchor.
    """
    return RunConfig(
        stage="baseline",
        run_name="baseline",
        mode="train",
        model="mlp",
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        lr_step=args.lr_step,
        lr_gamma=args.lr_gamma,
        hidden_sizes=[512, 256, 128],
        act_func="relu",
        dropout=0.3,
        bn="after_act",
        regula="L2",
        regula_coeff=1e-4,
        seed=args.tune_seed,
    )


def build_regularization_variants() -> List[Dict[str, Any]]:
    """Build a joint regularization search grid with term-specific coeff ranges.

    L1 and L2 are tuned jointly with different coefficient priors because they
    operate at different scales in practice.

    Returns:
        List[Dict[str, Any]]: Variant dictionaries for joint
            ``(regula, regula_coeff)`` search.
    """
    l1_coeffs = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
    l2_coeffs = [1e-6, 3e-6, 1e-5, 1e-4, 1e-3]

    variants: List[Dict[str, Any]] = []
    variants.extend({"regula": "L1", "regula_coeff": c} for c in l1_coeffs)
    variants.extend({"regula": "L2", "regula_coeff": c} for c in l2_coeffs)
    return variants

def main() -> None:
    """Run the full experiment pipeline and write structured artifacts.

    The pipeline performs baseline anchoring, stage-wise tuning on train/val,
    and final multi-seed confirmation on test data for baseline and tuned models.
    """
    parser = argparse.ArgumentParser(description="Industry-style experiment runner for main.py")
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--python-exe", type=str, default=sys.executable)
    parser.add_argument("--results-dir", type=str, default="results/experiments")

    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-step", type=int, default=5)
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument("--tune-seed", type=int, default=42)
    parser.add_argument("--eval-seeds", type=str, default="42,123,999")

    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    results_dir = (project_root / args.results_dir).resolve()

    api = MainPyAPI(project_root=project_root, python_exe=args.python_exe, results_dir=results_dir)

    runs_csv = results_dir / "runs.csv"
    epochs_csv = results_dir / "epochs.csv"
    classes_csv = results_dir / "class_metrics.csv"
    runs_jsonl = results_dir / "runs.jsonl"

    all_run_records: List[Dict[str, Any]] = []
    all_epoch_rows: List[Dict[str, Any]] = []
    all_class_rows: List[Dict[str, Any]] = []

    baseline_cfg = build_baseline(args)

    # Baseline anchor (never changes)
    baseline_out = api.run(baseline_cfg)
    baseline_result: RunResult = baseline_out["result"]
    baseline_record = asdict(baseline_result)
    baseline_record.update(baseline_result.config)
    all_run_records.append(baseline_record)
    all_epoch_rows.extend([{"run_id": baseline_result.run_id, "stage": "baseline", **r} for r in baseline_out["epochs"]])
    all_class_rows.extend([{"run_id": baseline_result.run_id, "stage": "baseline", **r} for r in baseline_out["classes"]])

    current_best = baseline_cfg

    # Sequential tuning on train/val only (test set untouched during tuning).
    # Architecture is selected jointly first (depth + width) before other factors.
    architecture_variants = [
        {"hidden_sizes": [256]},
        {"hidden_sizes": [512]},
        {"hidden_sizes": [1024]},

        {"hidden_sizes": [256, 128]},
        {"hidden_sizes": [512, 256]},
        {"hidden_sizes": [1024, 512]},

        {"hidden_sizes": [256, 128, 64]},
        {"hidden_sizes": [512, 256, 128]},
        {"hidden_sizes": [1024, 512, 256]},

        {"hidden_sizes": [256, 128, 64, 32]},
        {"hidden_sizes": [512, 256, 128, 64]},
        {"hidden_sizes": [1024, 512, 256, 128]},
    ]

    regularization_variants = build_regularization_variants()

    stage_defs = [
        ("architecture", architecture_variants),
        ("training_lr", [{"lr": 1e-2}, {"lr": 1e-3}, {"lr": 3e-4}]),
        ("activation", [{"act_func": "relu"}, {"act_func": "leaky_relu"}, {"act_func": "gelu"}, {"act_func": "mish"}, {"act_func": "sigmoid"}]),
        ("batchnorm", [{"bn": "omit"}, {"bn": "before_act"}, {"bn": "after_act"}]),
        ("dropout", [{"dropout": 0.0}, {"dropout": 0.1}, {"dropout": 0.3}, {"dropout": 0.5}]),
        ("regularization", regularization_variants),
    ]

    stage_choices: List[Dict[str, Any]] = []

    for stage_name, variants in stage_defs:
        sweep = run_stage(api, stage_name, replace(current_best, mode="train"), variants)
        all_run_records.extend(sweep["records"])
        all_epoch_rows.extend(sweep["epochs"])
        all_class_rows.extend(sweep["classes"])

        winner = best_by_val(sweep["records"])
        winner_cfg = {k: winner[k] for k in asdict(current_best).keys()}
        current_best = RunConfig(**winner_cfg)
        stage_choices.append(
            {
                "stage": stage_name,
                "selected_run_id": winner["run_id"],
                "selected_best_val_acc": winner["best_val_acc"],
                "selected_config": winner_cfg,
            }
        )
        print(f"  -> Selected {winner['run_id']} (best_val_acc={winner['best_val_acc']})")

    # Final confirmatory evaluation on unseen test split with multiple seeds.
    eval_seeds = parse_seeds(args.eval_seeds)
    final_runs: List[Dict[str, Any]] = []

    for seed in eval_seeds:
        tuned_cfg = replace(current_best, stage="final", run_name="tuned", mode="both", seed=seed)
        base_cfg = replace(baseline_cfg, stage="final", run_name="baseline", mode="both", seed=seed)

        for cfg in (base_cfg, tuned_cfg):
            out = api.run(cfg)
            result: RunResult = out["result"]
            rec = asdict(result)
            rec.update(result.config)
            all_run_records.append(rec)
            final_runs.append(rec)
            all_epoch_rows.extend([{"run_id": result.run_id, "stage": "final", **r} for r in out["epochs"]])
            all_class_rows.extend([{"run_id": result.run_id, "stage": "final", **r} for r in out["classes"]])

    append_csv(runs_csv, all_run_records)
    append_csv(epochs_csv, all_epoch_rows)
    append_csv(classes_csv, all_class_rows)
    append_jsonl(runs_jsonl, all_run_records)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "results_dir": str(results_dir),
        "baseline_run_id": baseline_result.run_id,
        "stage_selections": stage_choices,
        "final_eval_seeds": eval_seeds,
        "final_runs": final_runs,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nDone. Structured outputs:")
    print(f"- {runs_csv}")
    print(f"- {epochs_csv}")
    print(f"- {classes_csv}")
    print(f"- {runs_jsonl}")
    print(f"- {results_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
