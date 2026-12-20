#!/usr/bin/env python3
"""
Evaluate a saved finetuned model across all 10 (corruption, level) pairings:
  - noise levels 1..5
  - brightness levels 1..5

Uses the repository's existing datasets/models loaders and computes both
accuracy and perturbation robustness:
    E_{eps ~ E}[ P_{(x, y) ~ D}( f(eps(x)) = f(x) ) ]

Outputs (under <output-dir>/<model>_<dataset>_robustness_eval/):
  - summary_report.txt
  - summary_report.csv
  - reports/<model>_<dataset_tag>_report.txt  (clean + all 10 pairings, incl. per-class & confusion matrix)


Usage: 

python eval.py \
  --model resnet18 \
  --dataset places365_small \
  --data-root ./data \
  --checkpoint ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
  --output-dir ./outputs \
  --noise-trials 3
"""

import argparse
import csv
import os
import random
import statistics
from typing import Any, Dict, List, Tuple

import torch
from tqdm import tqdm

from datasets import load_dataset_config
from models import get_model_required_size, load_model_config

PAIRINGS: List[Tuple[str, int]] = (
    [("noise", lvl) for lvl in range(1, 6)]
    + [("brightness", lvl) for lvl in range(1, 6)]
)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    torch.manual_seed(worker_seed)
    random.seed(worker_seed)


def verify_dataset_alignment(clean_ds: Any, corr_ds: Any, tag: str) -> None:
    if len(clean_ds) != len(corr_ds):
        raise RuntimeError(
            f"Length mismatch for {tag}: clean={len(clean_ds)} vs corrupted={len(corr_ds)}"
        )
    if hasattr(clean_ds, "imgs") and hasattr(corr_ds, "imgs"):
        for idx, ((p_clean, y_clean), (p_corr, y_corr)) in enumerate(
            zip(clean_ds.imgs, corr_ds.imgs)
        ):
            if p_clean != p_corr or y_clean != y_corr:
                raise RuntimeError(
                    f"Sample order mismatch for {tag} at index {idx}: "
                    f"({p_clean}, {y_clean}) vs ({p_corr}, {y_corr})"
                )


def make_eval_loader(
    dataset: Any,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> torch.utils.data.DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # Must remain False so f(eps(x)) aligns with f(x)
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=seed_worker,
    )


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    desc: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_preds: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    for x, y in tqdm(loader, desc=desc, leave=False):
        preds = model(x.to(device, non_blocking=(device.type == "cuda"))).argmax(1).cpu()
        all_preds.append(preds.view(-1).long())
        all_targets.append(y.view(-1).long().cpu())
    return torch.cat(all_preds, dim=0), torch.cat(all_targets, dim=0)


def update_confusion_matrix(
    cm: torch.Tensor, targets: torch.Tensor, preds: torch.Tensor, n_cls: int
) -> None:
    idx = targets * n_cls + preds
    cm += torch.bincount(idx, minlength=n_cls * n_cls).view(n_cls, n_cls)


def format_and_save_pairing_report(
    report_path: str,
    model_name: str,
    dataset_name: str,
    corr_desc: str,
    trials: int,
    classes: List[str],
    cm: torch.Tensor,
    per_class_robust_hits: torch.Tensor,
    per_class_totals: torch.Tensor,
    acc_pct: float,
    acc_std_pct: float,
    robust_prob: float,
    robust_std_prob: float,
) -> None:
    n_cls = len(classes)
    correct = int(cm.diag().sum().item())
    total = int(cm.sum().item())
    robust_hits = int(per_class_robust_hits.sum().item())
    flip_pct = (1.0 - robust_prob) * 100.0

    trial_note = f" (across {trials} trials)" if trials > 1 else ""
    acc_std_note = f" ± {acc_std_pct:.2f} pp" if trials > 1 else ""
    rob_std_note = f" ± {robust_std_prob:.4f}" if trials > 1 else ""

    lines = [
        f"Model: {model_name} | Dataset: {dataset_name} | Corruption: {corr_desc}",
        f"Overall Test Accuracy: {acc_pct:.2f}%{acc_std_note} ({correct}/{total}){trial_note}",
        (
            f"Perturbation Robustness P(f(eps(x)) = f(x)): "
            f"{robust_prob:.4f}{rob_std_note} ({robust_prob * 100:.2f}%, {robust_hits}/{total})"
            f" | Flip Rate: {flip_pct:.2f}%"
        ),
        "-" * 75,
        "Per-Class Accuracy & Perturbation Robustness (indexed to preserve duplicate labels):",
    ]

    idx_w = len(str(max(n_cls - 1, 0)))
    cls_w = max(12, max(len(c) for c in classes))

    for i, c in enumerate(classes):
        c_ok = int(cm[i, i].item())
        c_tot = int(cm[i].sum().item())
        c_rob_hits = int(per_class_robust_hits[i].item())
        c_rob_tot = int(per_class_totals[i].item())

        c_acc = (100.0 * c_ok / c_tot) if c_tot > 0 else 0.0
        c_rob = (c_rob_hits / c_rob_tot) if c_rob_tot > 0 else 0.0

        lines.append(
            f"  [{i:0{idx_w}d}] {c:<{cls_w}} : "
            f"Acc {c_acc:6.2f}% ({c_ok}/{c_tot}) | "
            f"Perturb. Robustness {c_rob:.4f} ({c_rob * 100:6.2f}%, {c_rob_hits}/{c_rob_tot})"
        )

    cm_title = "Confusion Matrix (Rows = Actual, Columns = Predicted):"
    if trials > 1:
        cm_title = f"Confusion Matrix summed over {trials} trials (Rows = Actual, Columns = Predicted):"

    header = f"{'Actual / Pred':<14}" + "".join(f"{c[:6]:>7}" for c in classes)
    lines += ["\n" + "=" * 75, cm_title + "\n", header, "-" * len(header)]
    for i, c in enumerate(classes):
        lines.append(f"{c:<14}" + "".join(f"{cm[i, j].item():>7}" for j in range(n_cls)))

    report_text = "\n".join(lines) + "\n"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)


def mean_row(label: str, rows: List[Dict[str, Any]], clean_acc: float) -> Dict[str, Any]:
    acc_mean = sum(r["accuracy_pct"] for r in rows) / len(rows)
    rob_mean = sum(r["perturbation_robustness"] for r in rows) / len(rows)
    return {
        "corruption": label,
        "level": "-",
        "trials": "-",
        "correct": "-",
        "total": "-",
        "accuracy_pct": acc_mean,
        "accuracy_drop_pp": clean_acc - acc_mean,
        "perturbation_robustness": rob_mean,
        "perturbation_robustness_pct": rob_mean * 100.0,
        "flip_rate_pct": (1.0 - rob_mean) * 100.0,
        "acc_std_pp": "",
        "robustness_std": "",
        "report_file": "",
    }


def save_summary_reports(
    eval_dir: str,
    model_name: str,
    dataset_name: str,
    checkpoint_path: str,
    noise_trials: int,
    clean_row: Dict[str, Any],
    pairing_rows: List[Dict[str, Any]],
) -> None:
    clean_acc = clean_row["accuracy_pct"]
    noise_rows = [r for r in pairing_rows if r["corruption"] == "noise"]
    brightness_rows = [r for r in pairing_rows if r["corruption"] == "brightness"]

    agg_rows = [
        mean_row("mean_noise (1-5)", noise_rows, clean_acc),
        mean_row("mean_brightness (1-5)", brightness_rows, clean_acc),
        mean_row("mean_all_10", pairing_rows, clean_acc),
    ]

    csv_path = os.path.join(eval_dir, "summary_report.csv")
    csv_fields = [
        "corruption",
        "level",
        "trials",
        "correct",
        "total",
        "accuracy_pct",
        "accuracy_drop_pp",
        "perturbation_robustness",
        "perturbation_robustness_pct",
        "flip_rate_pct",
        "acc_std_pp",
        "robustness_std",
        "report_file",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in [clean_row] + pairing_rows + agg_rows:
            writer.writerow({k: r[k] for k in csv_fields})

    header = (
        f"{'Corruption':<22} {'Lvl':>3} | {'Accuracy':>8} {'Drop(pp)':>8} | "
        f"{'P(f(e(x))=f(x))':>15} {'Robust%':>8} {'Flip%':>7}"
    )
    sep = "-" * len(header)
    lines = [
        "Robustness Evaluation Summary",
        "=" * len(header),
        f"Model        : {model_name}",
        f"Dataset      : {dataset_name}",
        f"Checkpoint   : {checkpoint_path}",
        f"Noise trials : {noise_trials} (brightness is deterministic, 1 pass)",
        "Definition   : Perturbation Robustness = E_{eps ~ E}[ P_{(x,y) ~ D}( f(eps(x)) = f(x) ) ]",
        "",
        header,
        sep,
    ]

    def fmt_row(r: Dict[str, Any]) -> str:
        lvl_str = str(r["level"])
        return (
            f"{r['corruption']:<22} {lvl_str:>3} | "
            f"{r['accuracy_pct']:7.2f}% {r['accuracy_drop_pp']:+8.2f} | "
            f"{r['perturbation_robustness']:15.4f} {r['perturbation_robustness_pct']:7.2f}% "
            f"{r['flip_rate_pct']:6.2f}%"
        )

    lines.append(fmt_row(clean_row))
    lines.append(sep)
    for r in pairing_rows:
        lines.append(fmt_row(r))
    lines.append(sep)
    for r in agg_rows:
        lines.append(fmt_row(r))

    lines += [
        "",
        "Notes:",
        "  Drop(pp)        = Clean Accuracy - Corrupted Accuracy (percentage points)",
        "  P(f(e(x))=f(x)) = Fraction of validation predictions unchanged vs. clean baseline (1.0 = fully robust)",
        "  Flip%           = 100 * (1 - P(f(e(x))=f(x)))",
        "  mean_all_10     = Empirical E_{eps ~ E}[P(f(e(x)) = f(x))] assuming uniform E over the 10 pairings",
        "",
    ]

    txt_path = os.path.join(eval_dir, "summary_report.txt")
    summary_text = "\n".join(lines)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"Saved summary report (TXT): {txt_path}")
    print(f"Saved summary report (CSV): {csv_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a finetuned checkpoint across all 10 (noise/brightness, level 1-5) pairings."
    )
    p.add_argument("--checkpoint", type=str, required=True, help="Path to saved finetuned checkpoint (.pth)")
    p.add_argument("--model", default="deit_tiny", help="Model name passed to load_model_config")
    p.add_argument("--dataset", default="places365_small", help="Dataset name passed to load_dataset_config")
    p.add_argument("--data-root", default="./data", help="Root directory for dataset")
    p.add_argument("--output-dir", default="./outputs", help="Base output directory")
    p.add_argument("--batch-size", type=int, default=None, help="Override dataset default batch size")
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader num_workers")
    p.add_argument(
        "--noise-trials",
        type=int,
        default=1,
        help="Monte Carlo passes per Gaussian noise level to estimate E_eps (default: 1)",
    )
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed for reproducible noise draws")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.noise_trials < 1:
        raise ValueError("--noise-trials must be >= 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    req_size = get_model_required_size(args.model)

    # 1. Load clean dataset configuration
    clean_cfg = load_dataset_config(
        args.dataset,
        args.data_root,
        req_size,
        noise_level=None,
        brightness_level=None,
    )
    bs = args.batch_size or clean_cfg.batch_size
    n_cls = clean_cfg.num_classes
    classes = clean_cfg.classes

    # 2. Build model and load finetuned checkpoint (pretrained=False since checkpoint overwrites weights)
    model_cfg = load_model_config(
        args.model,
        n_cls,
        clean_cfg.image_size,
        pretrained=False,
        lr=None,
        epochs=1,
    )
    model = model_cfg.model.to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint} ({model_cfg.name} on {device})")

    eval_dir = os.path.join(args.output_dir, f"{model_cfg.name}_{clean_cfg.name}_robustness_eval")
    reports_dir = os.path.join(eval_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    # 3. Clean baseline evaluation: computes f(x)
    clean_loader = make_eval_loader(clean_cfg.test_dataset, bs, args.num_workers, pin_memory, args.seed)
    clean_preds, clean_targets = predict(model, clean_loader, device, desc="Evaluating clean baseline")

    clean_cm = torch.zeros(n_cls, n_cls, dtype=torch.int64)
    update_confusion_matrix(clean_cm, clean_targets, clean_preds, n_cls)
    clean_correct = int(clean_cm.diag().sum().item())
    clean_total = int(clean_cm.sum().item())
    clean_acc = 100.0 * clean_correct / clean_total

    clean_class_totals = torch.bincount(clean_targets, minlength=n_cls)
    clean_report_name = f"{model_cfg.name}_{clean_cfg.name}_report.txt"
    clean_report_path = os.path.join(reports_dir, clean_report_name)
    format_and_save_pairing_report(
        report_path=clean_report_path,
        model_name=model_cfg.name,
        dataset_name=clean_cfg.name,
        corr_desc="none (clean baseline)",
        trials=1,
        classes=classes,
        cm=clean_cm,
        per_class_robust_hits=clean_class_totals.clone(),
        per_class_totals=clean_class_totals.clone(),
        acc_pct=clean_acc,
        acc_std_pct=0.0,
        robust_prob=1.0,
        robust_std_prob=0.0,
    )

    clean_row: Dict[str, Any] = {
        "corruption": "clean",
        "level": "-",
        "trials": 1,
        "correct": clean_correct,
        "total": clean_total,
        "accuracy_pct": clean_acc,
        "accuracy_drop_pp": 0.0,
        "perturbation_robustness": 1.0,
        "perturbation_robustness_pct": 100.0,
        "flip_rate_pct": 0.0,
        "acc_std_pp": 0.0,
        "robustness_std": 0.0,
        "report_file": os.path.join("reports", clean_report_name),
    }
    print(f"Clean baseline | Acc: {clean_acc:.2f}% ({clean_correct}/{clean_total})")

    # 4. Evaluate all 10 (corruption, level) pairings
    pairing_rows: List[Dict[str, Any]] = []
    for idx, (corruption, level) in enumerate(PAIRINGS, start=1):
        corr_tag = f"{corruption}{level}"
        noise_level = level if corruption == "noise" else None
        brightness_level = level if corruption == "brightness" else None
        trials = args.noise_trials if corruption == "noise" else 1

        corr_cfg = load_dataset_config(
            args.dataset,
            args.data_root,
            req_size,
            noise_level=noise_level,
            brightness_level=brightness_level,
        )
        if corr_cfg.num_classes != n_cls:
            raise RuntimeError(
                f"num_classes mismatch for {corr_tag}: {corr_cfg.num_classes} vs {n_cls}"
            )
        verify_dataset_alignment(clean_cfg.test_dataset, corr_cfg.test_dataset, corr_tag)

        dataset_tag = corr_cfg.name if corr_tag in corr_cfg.name else f"{corr_cfg.name}_{corr_tag}"
        prefix = f"{model_cfg.name}_{dataset_tag}"

        cm = torch.zeros(n_cls, n_cls, dtype=torch.int64)
        per_class_robust_hits = torch.zeros(n_cls, dtype=torch.int64)
        per_class_totals = torch.zeros(n_cls, dtype=torch.int64)
        trial_accs: List[float] = []
        trial_robs: List[float] = []

        for t in range(trials):
            trial_seed = args.seed + idx * 1000 + t
            torch.manual_seed(trial_seed)
            loader = make_eval_loader(
                corr_cfg.test_dataset, bs, args.num_workers, pin_memory, trial_seed
            )
            desc = f"[{idx}/{len(PAIRINGS)}] {corr_tag}" + (f" (trial {t + 1}/{trials})" if trials > 1 else "")
            corr_preds, corr_targets = predict(model, loader, device, desc=desc)

            if not torch.equal(corr_targets, clean_targets):
                raise RuntimeError(f"Target misalignment detected for {corr_tag} (trial {t + 1})")

            update_confusion_matrix(cm, corr_targets, corr_preds, n_cls)
            unchanged = corr_preds.eq(clean_preds)

            trial_accs.append(float(corr_preds.eq(corr_targets).float().mean().item()) * 100.0)
            trial_robs.append(float(unchanged.float().mean().item()))

            per_class_totals += torch.bincount(corr_targets, minlength=n_cls)
            per_class_robust_hits += torch.bincount(corr_targets[unchanged], minlength=n_cls)

        acc_pct = sum(trial_accs) / trials
        acc_std_pct = statistics.stdev(trial_accs) if trials > 1 else 0.0
        rob_prob = sum(trial_robs) / trials
        rob_std_prob = statistics.stdev(trial_robs) if trials > 1 else 0.0

        report_name = f"{prefix}_report.txt"
        report_path = os.path.join(reports_dir, report_name)
        format_and_save_pairing_report(
            report_path=report_path,
            model_name=model_cfg.name,
            dataset_name=corr_cfg.name,
            corr_desc=f"{corruption} (level {level})",
            trials=trials,
            classes=classes,
            cm=cm,
            per_class_robust_hits=per_class_robust_hits,
            per_class_totals=per_class_totals,
            acc_pct=acc_pct,
            acc_std_pct=acc_std_pct,
            robust_prob=rob_prob,
            robust_std_prob=rob_std_prob,
        )

        row: Dict[str, Any] = {
            "corruption": corruption,
            "level": level,
            "trials": trials,
            "correct": int(cm.diag().sum().item()),
            "total": int(cm.sum().item()),
            "accuracy_pct": acc_pct,
            "accuracy_drop_pp": clean_acc - acc_pct,
            "perturbation_robustness": rob_prob,
            "perturbation_robustness_pct": rob_prob * 100.0,
            "flip_rate_pct": (1.0 - rob_prob) * 100.0,
            "acc_std_pp": acc_std_pct if trials > 1 else "",
            "robustness_std": rob_std_prob if trials > 1 else "",
            "report_file": os.path.join("reports", report_name),
        }
        pairing_rows.append(row)
        print(
            f"[{idx:2d}/{len(PAIRINGS)}] {corr_tag:<12} | "
            f"Acc: {acc_pct:6.2f}% ({row['accuracy_drop_pp']:+6.2f} pp) | "
            f"Perturb. Robustness: {rob_prob:.4f} ({rob_prob * 100:6.2f}%)"
        )

    # 5. Write combined summary report
    save_summary_reports(
        eval_dir=eval_dir,
        model_name=model_cfg.name,
        dataset_name=clean_cfg.name,
        checkpoint_path=args.checkpoint,
        noise_trials=args.noise_trials,
        clean_row=clean_row,
        pairing_rows=pairing_rows,
    )


if __name__ == "__main__":
    main()