import random
import torch
import torch.nn.functional as F
from . import sample_per_class, get_raw_image, plot_saliency_grid


def _select_class_samples(model, dataset, target_class, num_correct, num_wrong, device, seed=42):
    if num_correct < 0 or num_wrong < 0:
        raise ValueError("num_correct and num_wrong must be non-negative.")

    if isinstance(target_class, str):
        if target_class not in dataset.classes:
            raise ValueError(f"Unknown class '{target_class}'. Available: {dataset.classes}")
        target_idx = dataset.classes.index(target_class)
        class_name = target_class
    else:
        target_idx = int(target_class)
        if not (0 <= target_idx < len(dataset.classes)):
            raise IndexError(f"Class index {target_idx} out of range [0, {len(dataset.classes) - 1}]")
        class_name = dataset.classes[target_idx]

    targets = getattr(dataset, "targets", getattr(dataset, "labels", None))
    if targets is not None and len(targets) == len(dataset):
        class_indices = [i for i, t in enumerate(targets) if int(t) == target_idx]
    else:
        class_indices = [i for i in range(len(dataset)) if int(dataset[i][1]) == target_idx]

    random.Random(seed).shuffle(class_indices)

    correct_indices, wrong_indices = [], []
    with torch.no_grad():
        for idx in class_indices:
            if len(correct_indices) >= num_correct and len(wrong_indices) >= num_wrong:
                break
            img, label = dataset[idx]
            pred_idx = model(img.unsqueeze(0).to(device)).argmax(-1).item()
            is_correct = pred_idx == int(label)
            if is_correct and len(correct_indices) < num_correct:
                correct_indices.append(idx)
            elif not is_correct and len(wrong_indices) < num_wrong:
                wrong_indices.append(idx)

    if len(correct_indices) < num_correct:
        print(f"Warning: requested {num_correct} correct samples for '{class_name}', found {len(correct_indices)}.")
    if len(wrong_indices) < num_wrong:
        print(f"Warning: requested {num_wrong} wrong samples for '{class_name}', found {len(wrong_indices)}.")

    return class_name, correct_indices, wrong_indices


def _extract_legrad_for_indices(model, dataset, indices, device, target_mode="predicted", layers=None):
    if not indices:
        return []

    num_prefix = getattr(model, "num_prefix_tokens", 1)
    target_blocks = model.blocks if layers is None else [model.blocks[i] for i in layers]

    fused_flags, attns, hooks = [], [], []
    for blk in target_blocks:
        if hasattr(blk.attn, "fused_attn"):
            fused_flags.append((blk.attn, blk.attn.fused_attn))
            blk.attn.fused_attn = False
        hooks.append(blk.attn.attn_drop.register_forward_hook(lambda m, inp, out: attns.append(inp[0])))

    entries = []
    try:
        for idx in indices:
            attns.clear()
            orig_img = get_raw_image(dataset, idx)
            trans_img, label = dataset[idx]
            label = int(label)

            with torch.enable_grad():
                logits = model(trans_img.unsqueeze(0).to(device))
                pred_idx = logits.argmax(-1).item()
                score = logits[0, pred_idx if target_mode == "predicted" else label]
                grads = torch.autograd.grad(score, attns, retain_graph=False)

            # LeGrad: ReLU on attention gradients -> average over layers, heads, and query tokens
            grad_stack = F.relu(torch.stack(grads))                        # [L, 1, H, N_q, N_k]
            patch_scores = grad_stack.mean(dim=(0, 2, 3))[0, num_prefix:]  # [num_patches]

            g = int(patch_scores.shape[0] ** 0.5)
            amap = F.interpolate(
                patch_scores.reshape(1, 1, g, g).detach().cpu(),
                size=trans_img.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze().numpy()
            amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)

            entries.append({
                "index": idx,
                "original_image": orig_img,
                "transformed_image": trans_img.cpu(),
                "attention_map": amap,
                "true_label": dataset.classes[label],
                "predicted_label": dataset.classes[pred_idx],
            })
    finally:
        for h in hooks:
            h.remove()
        for m, f in fused_flags:
            m.fused_attn = f
        model.zero_grad(set_to_none=True)

    return entries


def extract_deit_attention_subset(
    model,
    dataset,
    samples_per_class=2,
    device=None,
    target_mode="predicted",
    layers=None,
    seed=42,
):
    """
    Extracts LeGrad saliency maps across transformer blocks for a balanced per-class subset.
    """
    device = device or next(model.parameters()).device
    model.eval()
    indices = sample_per_class(dataset, samples_per_class, seed)
    entries = _extract_legrad_for_indices(model, dataset, indices, device, target_mode, layers)

    results = {c: [] for c in dataset.classes}
    for entry in entries:
        results[entry["true_label"]].append(entry)
    return results


def extract_deit_attention_class(
    model,
    dataset,
    target_class,
    num_correct=2,
    num_wrong=2,
    device=None,
    target_mode="predicted",
    layers=None,
    seed=42,
):
    """
    Extracts LeGrad saliency maps for a single class split into requested counts of correct and wrong predictions.
    """
    device = device or next(model.parameters()).device
    model.eval()

    class_name, correct_idx, wrong_idx = _select_class_samples(
        model, dataset, target_class, num_correct, num_wrong, device, seed
    )
    entries = _extract_legrad_for_indices(
        model, dataset, correct_idx + wrong_idx, device, target_mode, layers
    )

    correct_entries = [e for e in entries if e["predicted_label"] == e["true_label"]]
    wrong_entries = [e for e in entries if e["predicted_label"] != e["true_label"]]

    results = {}
    if correct_entries:
        results[f"{class_name} (Correct)"] = correct_entries
    if wrong_entries:
        results[f"{class_name} (Wrong)"] = wrong_entries
    return results


extract_deit_legrad_subset = extract_deit_attention_subset
extract_deit_legrad_class = extract_deit_attention_class


def plot_attention_grid(
    results,
    save_path="deit_attention_maps.png",
    mean=(0.4914, 0.4822, 0.4465),
    std=(0.2023, 0.1994, 0.2010),
):
    plot_saliency_grid(results, save_path, title="LeGrad", mean=mean, std=std)