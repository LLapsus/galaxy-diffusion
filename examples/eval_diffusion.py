"""
Evaluate a latent diffusion model over a range of guidance scales.

Generates N_PER_CLASS images per class at each guidance scale and reports
per-class precision and recall using the trained CNN classifier.

Outputs (in --out_dir):
  metrics.csv          — guidance_scale, class_id, class_name, recall, precision
  summary.csv          — guidance_scale, overall_recall, macro_recall, macro_precision
  confusion_w{w}.png   — row-normalised confusion matrix per guidance scale
  recall_vs_w.png      — per-class recall as a function of w
  precision_vs_w.png   — per-class precision as a function of w

Usage:
  python examples/eval_diffusion.py \
    --diff_ckpt models/latent_diffusion_galaxy10_xattn_v1.pth \
    --clf_ckpt  models/galaxy10_classifier.pth \
    --scales 1.0 1.5 2.0 2.5 3.0 3.5 4.0 5.0 \
    --n_per_class 200 \
    --cfg_rescale 0.7
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix

from galaxy_diffusion.data.datasets import Galaxy10Dataset
from galaxy_diffusion.evaluation import classify_images, generate_images
from galaxy_diffusion.models.classifier import GalaxyCNN
from galaxy_diffusion.models.unet import LatentUNet, LatentUNetCA
from galaxy_diffusion.models.vae import VAE

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = Galaxy10Dataset.CLASS_NAMES
NUM_CLASSES = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_diffusion_model(diff_ckpt, device):
    vae = VAE(**diff_ckpt["vae_config"]).to(device)
    vae.load_state_dict(diff_ckpt["vae_state_dict"])
    vae.eval()

    unet_type = diff_ckpt.get("unet_type", "LatentUNet")
    if unet_type == "LatentUNetCA":
        model = LatentUNetCA(**diff_ckpt["unet_config"]).to(device)
    else:
        model = LatentUNet(**diff_ckpt["unet_config"]).to(device)
    model.load_state_dict(diff_ckpt["model_state_dict"])
    model.eval()

    return vae, model, unet_type


def compute_metrics(preds, labels):
    """Return per-class recall and precision arrays."""
    recall    = np.zeros(NUM_CLASSES)
    precision = np.zeros(NUM_CLASSES)
    for c in range(NUM_CLASSES):
        true_mask = labels == c
        pred_mask = preds == c
        recall[c]    = (preds[true_mask] == c).mean() if true_mask.any() else float("nan")
        precision[c] = (labels[pred_mask] == c).mean() if pred_mask.any() else float("nan")
    return recall, precision


def save_confusion_matrix(preds, labels, w, phi_tag, out_dir):
    cm = confusion_matrix(labels, preds, normalize="true")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Oranges", ax=ax,
                xticklabels=[str(i) for i in range(NUM_CLASSES)],
                yticklabels=[f"{i}: {n[:12]}" for i, n in enumerate(CLASS_NAMES)])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Intended")
    ax.set_title(f"Confusion matrix — w={w:.1f}, {phi_tag} (row-normalised)")
    plt.tight_layout()
    path = os.path.join(out_dir, f"confusion_w{w:.1f}_{phi_tag}.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    return path


def plot_metric_vs_w(scales, per_class_values, ylabel, title, out_path):
    """Line plot: one line per class + bold mean line."""
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, NUM_CLASSES))
    matrix = np.array(per_class_values)   # (n_scales, n_classes)
    for c in range(NUM_CLASSES):
        ax.plot(scales, matrix[:, c], marker="o", markersize=4,
                color=colors[c], alpha=0.6, label=CLASS_NAMES[c])
    mean_vals = np.nanmean(matrix, axis=1)
    ax.plot(scales, mean_vals, marker="o", markersize=6, linewidth=2.5,
            color="black", label="Macro mean")
    ax.set_xlabel("Guidance scale w")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--diff_ckpt",   required=True,
                   help="Diffusion model checkpoint (.pth)")
    p.add_argument("--clf_ckpt",    default="models/galaxy10_classifier.pth")
    p.add_argument("--out_dir",     default="outputs/eval_diffusion")
    p.add_argument("--scales",      type=float, nargs="+",
                   default=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
    p.add_argument("--n_per_class", type=int,   default=200)
    p.add_argument("--cfg_rescale", type=float, default=0.0,
                   help="CFG rescaling strength phi (0.0 = disabled)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Device: {DEVICE}", flush=True)
    print(f"Output: {args.out_dir}", flush=True)

    # Load classifier
    clf_ckpt = torch.load(args.clf_ckpt, map_location=DEVICE)
    clf = GalaxyCNN(num_classes=NUM_CLASSES).to(DEVICE)
    clf.load_state_dict(clf_ckpt["model_state_dict"])
    clf.eval()
    print(f"Classifier loaded — val acc: {clf_ckpt['val_acc']:.4f}", flush=True)

    # Load diffusion model
    diff_ckpt = torch.load(args.diff_ckpt, map_location=DEVICE)
    vae, model, unet_type = load_diffusion_model(diff_ckpt, DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{unet_type} loaded — {n_params/1e6:.2f}M params", flush=True)
    print(f"Scales: {args.scales}", flush=True)
    print(f"N per class: {args.n_per_class}  |  CFG rescale: {args.cfg_rescale}\n",
          flush=True)

    phi = args.cfg_rescale
    phi_tag = f"phi{phi}"

    # Open CSVs for progressive writing
    metrics_path = os.path.join(args.out_dir, f"metrics_{phi_tag}.csv")
    summary_path = os.path.join(args.out_dir, f"summary_{phi_tag}.csv")
    metrics_fields  = ["guidance_scale", "class_id", "class_name", "recall", "precision"]
    summary_fields  = ["guidance_scale", "overall_recall", "macro_recall", "macro_precision"]
    metrics_file = open(metrics_path, "w", newline="")
    summary_file = open(summary_path, "w", newline="")
    metrics_writer = csv.DictWriter(metrics_file, fieldnames=metrics_fields)
    summary_writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
    metrics_writer.writeheader()
    summary_writer.writeheader()

    # Accumulate results
    all_recall    = []   # (n_scales, n_classes)
    all_precision = []

    for w in args.scales:
        print(f"--- w={w:.1f} ---", flush=True)

        images, labels = generate_images(
            model, vae, diff_ckpt,
            classes=list(range(NUM_CLASSES)),
            guidance_scale=w,
            cfg_rescale=args.cfg_rescale,
            n_per_class=args.n_per_class,
            device=DEVICE,
            verbose=True,
        )

        preds, _ = classify_images(clf, images, DEVICE)
        recall, precision = compute_metrics(preds, labels)

        overall_recall   = (preds == labels).mean()
        macro_recall     = np.nanmean(recall)
        macro_precision  = np.nanmean(precision)

        all_recall.append(recall)
        all_precision.append(precision)

        summary_writer.writerow({
            "guidance_scale":   w,
            "overall_recall":   round(float(overall_recall),  4),
            "macro_recall":     round(float(macro_recall),    4),
            "macro_precision":  round(float(macro_precision), 4),
        })
        summary_file.flush()

        for c in range(NUM_CLASSES):
            metrics_writer.writerow({
                "guidance_scale": w,
                "class_id":       c,
                "class_name":     CLASS_NAMES[c],
                "recall":         round(float(recall[c]),    4),
                "precision":      round(float(precision[c]), 4),
            })
        metrics_file.flush()

        cm_path = save_confusion_matrix(preds, labels, w, phi_tag, args.out_dir)

        print(f"\n  {'Class':30s}  {'N':>4}  {'Recall':>7}  {'Precision':>10}", flush=True)
        print(f"  {'-'*56}", flush=True)
        for c in range(NUM_CLASSES):
            n = (labels == c).sum()
            print(f"  {CLASS_NAMES[c]:30s}  {n:>4}  {recall[c]:>7.3f}  {precision[c]:>10.3f}",
                  flush=True)
        print(f"  {'Macro mean':30s}  {'':>4}  {macro_recall:>7.3f}  {macro_precision:>10.3f}",
              flush=True)
        print(f"  Overall recall: {overall_recall:.4f}", flush=True)
        print(f"  Confusion matrix saved: {cm_path}\n", flush=True)

    metrics_file.close()
    summary_file.close()
    print(f"\nSaved {metrics_path}", flush=True)
    print(f"Saved {summary_path}", flush=True)

    # Plots
    recall_path = os.path.join(args.out_dir, f"recall_vs_w_{phi_tag}.png")
    plot_metric_vs_w(
        args.scales, all_recall,
        ylabel="Recall",
        title=f"Per-class recall vs guidance scale  (φ={phi}, N={args.n_per_class}/class)",
        out_path=recall_path,
    )
    print(f"Saved {recall_path}", flush=True)

    precision_path = os.path.join(args.out_dir, f"precision_vs_w_{phi_tag}.png")
    plot_metric_vs_w(
        args.scales, all_precision,
        ylabel="Precision",
        title=f"Per-class precision vs guidance scale  (φ={phi}, N={args.n_per_class}/class)",
        out_path=precision_path,
    )
    print(f"Saved {precision_path}", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
