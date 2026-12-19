import argparse
import os
import random
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset
import torchvision.transforms as T
from tqdm import tqdm

from datasets import load_dataset_config
from models import get_model_required_size, load_model_config


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_dataset_targets(dataset) -> torch.Tensor:
    targets = getattr(dataset, "targets", None)
    if targets is not None and len(targets) == len(dataset):
        return torch.as_tensor(targets, dtype=torch.long)

    labels = getattr(dataset, "labels", None)
    if labels is not None and len(labels) == len(dataset):
        return torch.as_tensor(labels, dtype=torch.long)

    # torchvision Places365 stores (path, label) tuples in .imgs
    imgs = getattr(dataset, "imgs", getattr(dataset, "samples", None))
    if imgs is not None and len(imgs) == len(dataset):
        return torch.tensor([int(y) for _, y in imgs], dtype=torch.long)

    return torch.tensor([int(dataset[i][1]) for i in range(len(dataset))], dtype=torch.long)


def make_deterministic_transform(data_cfg, include_blur: bool = False):
    """Builds a deterministic eval-style transform (stripping GaussianBlur unless requested)."""
    if not include_blur and hasattr(data_cfg.test_dataset, "transform"):
        tf = data_cfg.test_dataset.transform
        if isinstance(tf, T.Compose):
            ops = [op for op in tf.transforms if not isinstance(op, T.GaussianBlur)]
            return T.Compose(ops)

    sz = data_cfg.image_size
    return T.Compose([
        T.Resize(int(round(sz * 256 / 224))),
        T.CenterCrop(sz),
        T.ToTensor(),
        T.Normalize(data_cfg.mean, data_cfg.std),
    ])


def get_head_modules(model):
    """Returns [(attr_name, nn.Linear), ...] for ResNet ('fc') or DeiT ('head' / 'head_dist')."""
    if isinstance(getattr(model, "fc", None), nn.Linear):
        return [("fc", model.fc)]

    heads = []
    for attr in ("head", "head_dist"):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Linear):
            heads.append((attr, mod))

    if not heads:
        raise ValueError(
            "Could not find a supported nn.Linear head ('fc', 'head', or 'head_dist')."
        )

    feat_dim = heads[0][1].in_features
    if not all(m.in_features == feat_dim for _, m in heads):
        raise ValueError(f"Mismatched head in_features across {[n for n, _ in heads]}.")
    return heads


def select_k_shot_indices(targets: torch.Tensor, num_classes: int, k_shot: int, seed: int):
    by_class = [[] for _ in range(num_classes)]
    for idx, label in enumerate(targets.tolist()):
        by_class[label].append(idx)

    rng = random.Random(seed)
    selected = []
    shortfalls = []
    for cls_idx in range(num_classes):
        idxs = by_class[cls_idx]
        rng.shuffle(idxs)
        if len(idxs) < k_shot:
            shortfalls.append((cls_idx, len(idxs)))
        selected.extend(idxs[:k_shot])

    if shortfalls:
        print(
            f"Warning: {len(shortfalls)} class(es) had fewer than {k_shot} samples "
            f"(min available: {min(n for _, n in shortfalls)})."
        )

    selected.sort()
    return selected


def build_cache_path(cache_dir, model_name, dataset_tag, split, pretrained, image_size, suffix=""):
    pt_tag = "pretrained" if pretrained else "scratch"
    extra = f"_{suffix}" if suffix else ""
    fname = f"{model_name}_{dataset_tag}_{pt_tag}_{image_size}_{split}{extra}.pt"
    return os.path.join(cache_dir, fname)


def load_cache(path, expected_feat_dim, expected_model, expected_num_samples=None):
    cache = torch.load(path, map_location="cpu", weights_only=True)
    feats, labels = cache["features"], cache["labels"]
    if cache.get("model") != expected_model:
        raise ValueError(f"Cache {path} belongs to '{cache.get('model')}', expected '{expected_model}'.")
    if feats.shape[1] != expected_feat_dim:
        raise ValueError(f"Cache {path} has dim {feats.shape[1]}, expected {expected_feat_dim}.")
    if expected_num_samples is not None and feats.shape[0] != expected_num_samples:
        raise ValueError(
            f"Cache {path} has {feats.shape[0]} samples, expected {expected_num_samples}. "
            "Pass --overwrite-cache if your dataset split changed."
        )
    print(f"Loaded cached features ({feats.shape[0]} x {feats.shape[1]}, {feats.dtype}) from: {path}")
    return feats, labels


def save_cache(path, feats, labels, model_name, dataset_tag, split, pretrained, image_size):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "features": feats,
            "labels": labels,
            "model": model_name,
            "dataset": dataset_tag,
            "split": split,
            "pretrained": bool(pretrained),
            "image_size": int(image_size),
            "num_samples": int(labels.numel()),
        },
        path,
    )
    mb = os.path.getsize(path) / (1024 ** 2)
    print(f"Saved cached features ({feats.shape[0]} x {feats.shape[1]}, {mb:.1f} MB) to: {path}")


@torch.no_grad()
def extract_features(
    model,
    dataset,
    feat_dim: int,
    batch_size: int,
    num_workers: int,
    device,
    amp: bool = False,
    fp16_out: bool = False,
    desc: str = "Extracting features",
):
    """
    Temporarily swaps linear head(s) with nn.Identity() so both ResNet-18 ('fc')
    and DeiT-tiny ('head' / distilled 'head' + 'head_dist') return pre-logit features.
    """
    model.eval()
    heads = get_head_modules(model)
    orig_heads = {name: mod for name, mod in heads}
    for name in orig_heads:
        setattr(model, name, nn.Identity())

    n_samples = len(dataset)
    out_dtype = torch.float16 if fp16_out else torch.float32
    feats = torch.empty((n_samples, feat_dim), dtype=out_dtype)
    labels = torch.empty(n_samples, dtype=torch.long)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    use_amp = amp and device.type == "cuda"
    autocast_ctx = torch.amp.autocast(device_type="cuda", enabled=True) if use_amp else nullcontext()

    offset = 0
    try:
        for x, y in tqdm(loader, desc=desc):
            x = x.to(device, non_blocking=True)
            with autocast_ctx:
                f = model(x)
                if isinstance(f, (tuple, list)):
                    f = sum(f) / len(f)
            bs = f.shape[0]
            feats[offset : offset + bs] = f.to(dtype=out_dtype).cpu()
            labels[offset : offset + bs] = y.to(dtype=torch.long).cpu()
            offset += bs
    finally:
        for name, mod in orig_heads.items():
            setattr(model, name, mod)

    return feats, labels


def train_linear_probe(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    num_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device,
) -> nn.Linear:
    feat_dim = train_feats.shape[1]
    head = nn.Linear(feat_dim, num_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    probe_bs = max(1, min(batch_size, len(train_labels)))
    loader = DataLoader(
        TensorDataset(train_feats, train_labels),
        batch_size=probe_bs,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )

    head.train()
    bar = tqdm(range(epochs), desc="Training linear probe")
    for _ in bar:
        loss_sum = 0.0
        n_batches = 0
        for x, y in loader:
            x = x.to(device, dtype=torch.float32, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(head(x), y)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            n_batches += 1
        sched.step()
        bar.set_postfix(loss=f"{loss_sum / max(1, n_batches):.4f}", lr=f"{sched.get_last_lr()[0]:.2e}")

    return head


@torch.no_grad()
def evaluate_features(head: nn.Linear, test_feats: torch.Tensor, test_labels: torch.Tensor, num_classes: int, batch_size: int, device):
    head.eval()
    loader = DataLoader(
        TensorDataset(test_feats, test_labels),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    top5_k = min(5, num_classes)
    top5_correct = 0

    for x, y in tqdm(loader, desc="Evaluating linear probe"):
        x = x.to(device, dtype=torch.float32, non_blocking=True)
        logits = head(x).cpu()
        y_cpu = y.view(-1).to(dtype=torch.long)
        preds = logits.argmax(dim=1)
        cm += torch.bincount(y_cpu * num_classes + preds, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
        top5 = logits.topk(top5_k, dim=1).indices
        top5_correct += (top5 == y_cpu.unsqueeze(1)).any(dim=1).sum().item()

    return cm, top5_correct, top5_k


def build_report(model_name, dataset_name, k_shot, classes, cm, top5_correct, top5_k):
    n_cls = len(classes)
    correct, total = cm.diag().sum().item(), cm.sum().item()
    top1_acc = 100.0 * correct / total
    top5_acc = 100.0 * top5_correct / total
    shot_str = f"{k_shot}-shot" if k_shot is not None else "full"

    summary_lines = [
        f"Model: {model_name} | Dataset: {dataset_name} | Method: linear_probe ({shot_str})",
        f"Overall Top-1 Accuracy: {top1_acc:.2f}% ({correct}/{total})",
        f"Overall Top-{top5_k} Accuracy: {top5_acc:.2f}% ({top5_correct}/{total})",
        "-" * 40,
    ]

    per_class = []
    for i, c in enumerate(classes):
        c_ok, c_tot = cm[i, i].item(), cm[i].sum().item()
        c_acc = (100.0 * c_ok / c_tot) if c_tot > 0 else 0.0
        per_class.append((c_acc, c, c_ok, c_tot))

    file_lines = list(summary_lines) + ["Per-Class Accuracy:"]
    for c_acc, c, c_ok, c_tot in per_class:
        file_lines.append(f"  {c:<12}: {c_acc:.2f}% ({c_ok}/{c_tot})")

    header = f"{'Actual / Pred':<14}" + "".join(f"{c[:6]:>7}" for c in classes)
    file_lines += [
        "\n" + "=" * 75,
        "Confusion Matrix (Rows = Actual, Columns = Predicted):\n",
        header,
        "-" * len(header),
    ]
    for i, c in enumerate(classes):
        file_lines.append(f"{c:<14}" + "".join(f"{cm[i, j].item():>7}" for j in range(n_cls)))

    return "\n".join(file_lines), summary_lines, per_class, top1_acc, top5_acc


def main():
    p = argparse.ArgumentParser(description="Cached-feature linear probe for ResNet-18 and DeiT-tiny.")
    p.add_argument("--model", default="deit_tiny")
    p.add_argument("--dataset", default="places365")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--output-dir", default="./outputs")
    p.add_argument("--cache-dir", default="./feature_cache")
    p.add_argument("--save-path", type=str, default=None, help="Custom path to save the checkpoint")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=None, help="Batch size for backbone feature extraction")
    p.add_argument("--probe-batch-size", type=int, default=1024, help="Batch size for linear head training/eval")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--k-shot", type=int, default=None, help="If set, train on k random images per class")
    p.add_argument("--cache-full-train", action="store_true", help="With --k-shot, extract & cache full train set first for multi-k sweeps")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--allow-scratch", action="store_true", help="Allow running without --pretrained")
    p.add_argument("--blur", action="store_true")
    p.add_argument("--blur-train", action="store_true", help="Also apply Gaussian blur when extracting train features")
    p.add_argument("--blur-kernel", type=int, default=5)
    p.add_argument("--blur-sigma", type=float, default=2.0)
    p.add_argument("--amp", action="store_true", help="Use CUDA AMP during feature extraction")
    p.add_argument("--fp16-cache", action="store_true", help="Store cached embeddings as float16 to halve disk/RAM")
    p.add_argument("--overwrite-cache", action="store_true", help="Re-extract and overwrite existing cache files")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not args.pretrained and not args.allow_scratch:
        raise ValueError("Linear probing requires --pretrained weights (pass --allow-scratch to override).")
    if args.k_shot is not None and args.k_shot <= 0:
        raise ValueError("--k-shot must be a positive integer.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = load_dataset_config(
        args.dataset,
        args.data_root,
        get_model_required_size(args.model),
        blur=args.blur,
        kernel_size=args.blur_kernel,
        sigma=args.blur_sigma,
    )
    # Pass lr=None to load_model_config since the probe constructs its own AdamW optimizer
    model_cfg = load_model_config(
        args.model, data_cfg.num_classes, data_cfg.image_size, args.pretrained, None, args.epochs
    )
    model = model_cfg.model.to(device)
    model.eval()

    heads = get_head_modules(model)
    feat_dim = heads[0][1].in_features
    n_cls = data_cfg.num_classes
    extract_bs = args.batch_size or data_cfg.batch_size

    # Use canonical dataset name so clean train caches are shared across clean & blurred test runs
    base_ds_name = data_cfg.name[:-8] if data_cfg.name.endswith("_blurred") else data_cfg.name
    train_ds_tag = f"{base_ds_name}_blur_k{args.blur_kernel}_s{args.blur_sigma}" if args.blur_train else base_ds_name
    test_ds_tag = f"{base_ds_name}_blur_k{args.blur_kernel}_s{args.blur_sigma}" if args.blur else base_ds_name

    full_train_cache = build_cache_path(
        args.cache_dir, model_cfg.name, train_ds_tag, "train", args.pretrained, data_cfg.image_size
    )
    test_cache = build_cache_path(
        args.cache_dir, model_cfg.name, test_ds_tag, "test", args.pretrained, data_cfg.image_size
    )

    # 1. Load or extract train features (deterministic transform without random crop/flip)
    orig_train_tf = getattr(data_cfg.train_dataset, "transform", None)
    det_train_tf = make_deterministic_transform(data_cfg, include_blur=args.blur_train)

    use_full_cache = (not args.overwrite_cache and os.path.exists(full_train_cache))
    extract_full = (args.k_shot is None) or args.cache_full_train

    if use_full_cache:
        train_feats, train_labels = load_cache(
            full_train_cache, feat_dim, model_cfg.name, expected_num_samples=len(data_cfg.train_dataset)
        )
        if args.k_shot is not None:
            idx = select_k_shot_indices(train_labels, n_cls, args.k_shot, args.seed)
            train_feats, train_labels = train_feats[idx], train_labels[idx]
            print(f"Subsampled {len(train_labels)} train features ({args.k_shot}-shot, seed={args.seed}).")
    elif not extract_full:
        fewshot_cache = build_cache_path(
            args.cache_dir,
            model_cfg.name,
            train_ds_tag,
            "train",
            args.pretrained,
            data_cfg.image_size,
            suffix=f"k{args.k_shot}_seed{args.seed}",
        )
        if not args.overwrite_cache and os.path.exists(fewshot_cache):
            train_feats, train_labels = load_cache(fewshot_cache, feat_dim, model_cfg.name)
        else:
            all_targets = get_dataset_targets(data_cfg.train_dataset)
            idx = select_k_shot_indices(all_targets, n_cls, args.k_shot, args.seed)
            try:
                data_cfg.train_dataset.transform = det_train_tf
                train_feats, train_labels = extract_features(
                    model,
                    Subset(data_cfg.train_dataset, idx),
                    feat_dim,
                    extract_bs,
                    args.num_workers,
                    device,
                    amp=args.amp,
                    fp16_out=args.fp16_cache,
                    desc=f"Extracting {args.k_shot}-shot train features",
                )
            finally:
                if orig_train_tf is not None:
                    data_cfg.train_dataset.transform = orig_train_tf
            save_cache(fewshot_cache, train_feats, train_labels, model_cfg.name, train_ds_tag, "train", args.pretrained, data_cfg.image_size)
    else:
        try:
            data_cfg.train_dataset.transform = det_train_tf
            train_feats, train_labels = extract_features(
                model,
                data_cfg.train_dataset,
                feat_dim,
                extract_bs,
                args.num_workers,
                device,
                amp=args.amp,
                fp16_out=args.fp16_cache,
                desc="Extracting full train features",
            )
        finally:
            if orig_train_tf is not None:
                data_cfg.train_dataset.transform = orig_train_tf
        save_cache(full_train_cache, train_feats, train_labels, model_cfg.name, train_ds_tag, "train", args.pretrained, data_cfg.image_size)
        if args.k_shot is not None:
            idx = select_k_shot_indices(train_labels, n_cls, args.k_shot, args.seed)
            train_feats, train_labels = train_feats[idx], train_labels[idx]
            print(f"Subsampled {len(train_labels)} train features ({args.k_shot}-shot, seed={args.seed}).")

    # 2. Load or extract test features (keeps data_cfg.test_dataset's configured transform, including blur if --blur)
    if not args.overwrite_cache and os.path.exists(test_cache):
        test_feats, test_labels = load_cache(
            test_cache, feat_dim, model_cfg.name, expected_num_samples=len(data_cfg.test_dataset)
        )
    else:
        test_feats, test_labels = extract_features(
            model,
            data_cfg.test_dataset,
            feat_dim,
            extract_bs,
            args.num_workers,
            device,
            amp=args.amp,
            fp16_out=args.fp16_cache,
            desc="Extracting test features",
        )
        save_cache(test_cache, test_feats, test_labels, model_cfg.name, test_ds_tag, "test", args.pretrained, data_cfg.image_size)

    # 3. Train linear probe head on cached features
    probe_head = train_linear_probe(
        train_feats,
        train_labels,
        n_cls,
        epochs=args.epochs,
        batch_size=args.probe_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
    )

    # 4. Copy trained weights back into model head(s) (both head and head_dist if distilled DeiT)
    with torch.no_grad():
        for _, mod in heads:
            mod.weight.copy_(probe_head.weight.to(device=mod.weight.device, dtype=mod.weight.dtype))
            if mod.bias is not None and probe_head.bias is not None:
                mod.bias.copy_(probe_head.bias.to(device=mod.bias.device, dtype=mod.bias.dtype))

    # 5. Evaluate and write report
    cm, top5_correct, top5_k = evaluate_features(
        probe_head, test_feats, test_labels, n_cls, args.probe_batch_size, device
    )
    report, summary_lines, per_class, top1_acc, top5_acc = build_report(
        model_cfg.name, data_cfg.name, args.k_shot, data_cfg.classes, cm, top5_correct, top5_k
    )

    prefix = f"{model_cfg.name}_{data_cfg.name}"
    shot_suffix = f"_{args.k_shot}shot" if args.k_shot is not None else ""
    run_name = f"{prefix}_linear_probe{shot_suffix}"
    run_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    report_path = os.path.join(run_dir, f"{run_name}_accuracy_results.txt")
    with open(report_path, "w") as f:
        f.write(report + "\n")

    if n_cls <= 20:
        print(report)
    else:
        print("\n".join(summary_lines))
        sorted_cls = sorted(per_class, key=lambda t: t[0], reverse=True)
        print("Top 5 classes:")
        for c_acc, c, c_ok, c_tot in sorted_cls[:5]:
            print(f"  {c:<18}: {c_acc:.2f}% ({c_ok}/{c_tot})")
        print("Bottom 5 classes:")
        for c_acc, c, c_ok, c_tot in sorted_cls[-5:]:
            print(f"  {c:<18}: {c_acc:.2f}% ({c_ok}/{c_tot})")
        print(f"Full {n_cls}-class report and confusion matrix saved to: {report_path}")

    # 6. Save checkpoint compatible with train.py, gradcam.py, and legrad.py
    save_path = args.save_path or os.path.join(run_dir, f"{run_name}.pth")
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model": model_cfg.name,
            "dataset": data_cfg.name,
            "epochs": args.epochs,
            "method": "linear_probe",
            "k_shot": args.k_shot,
            "seed": args.seed,
            "top1_acc": top1_acc,
            "top5_acc": top5_acc,
        },
        save_path,
    )
    print(f"Saved linear probe checkpoint to: {save_path}")


if __name__ == "__main__":
    main()