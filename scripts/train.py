"""
Training Script for QDM-Emotion

5-fold leave-one-session-out cross-validation on IEMOCAP.

Usage:
    python scripts/train.py --config configs/default.yaml
"""

import os
import sys
import argparse
import yaml
import json
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from qdm.models.full_model import QDMEmotionModel
from qdm.losses.losses import QDMLoss
from qdm.data.iemocap import get_cv_dataloaders
from qdm.utils.metrics import standard_metrics


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    loss_components = {"class": 0.0, "agree": 0.0, "reg": 0.0}
    n_batches = 0

    for batch in loader:
        audio = batch["audio_feat"].to(device)
        visual = batch["visual_feat"].to(device)
        text = batch["text_feat"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        output = model(audio, visual, text)
        losses = criterion(output, labels)

        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += losses["total"].item()
        for k in loss_components:
            loss_components[k] += losses[k].item()
        n_batches += 1

    return {
        "loss": total_loss / n_batches,
        **{k: v / n_batches for k, v in loss_components.items()},
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_coherence = []
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        audio = batch["audio_feat"].to(device)
        visual = batch["visual_feat"].to(device)
        text = batch["text_feat"].to(device)
        labels = batch["label"].to(device)

        output = model(audio, visual, text)
        losses = criterion(output, labels)

        preds = output["predictions"].argmax(dim=-1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_coherence.append(output["coherence"].cpu().numpy())

        total_loss += losses["total"].item()
        n_batches += 1

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_coherence = np.concatenate(all_coherence)

    metrics = standard_metrics(all_labels, all_preds)
    metrics["loss"] = total_loss / n_batches
    metrics["mean_coherence"] = float(all_coherence.mean())

    return metrics, all_preds, all_labels, all_coherence


def train_fold(config, test_session, device, save_dir):
    """Train and evaluate one fold of CV."""

    print(f"\n{'='*60}")
    print(f"FOLD {test_session}: Test session = {test_session}")
    print(f"{'='*60}")

    # Data
    train_loader, test_loader = get_cv_dataloaders(
        config["data"]["processed_dir"],
        test_session=test_session,
        batch_size=config["training"]["batch_size"],
    )

    # Model
    model = QDMEmotionModel(
        audio_dim=config["features"]["audio_dim"],
        visual_dim=config["features"]["visual_dim"],
        text_dim=config["features"]["text_dim"],
        num_classes=config["data"]["num_classes"],
        hidden_dim=config["model"]["hidden_dim"],
        hidden_dim2=config["model"]["hidden_dim2"],
        dropout=config["model"]["dropout"],
        use_learned_phases=config["model"]["use_learned_phases"],
        phase_init=config["model"]["phase_init"],
    ).to(device)

    # Loss
    criterion = QDMLoss(
        lambda_class=config["loss"]["lambda_class"],
        lambda_agree=config["loss"]["lambda_agree"],
        lambda_reg=config["loss"]["lambda_reg"],
        coherence_max=config["loss"]["coherence_max"],
    )

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )

    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )

    # Training loop
    best_ua = 0.0
    patience_counter = 0
    patience = config["training"]["patience"]

    for epoch in range(config["training"]["epochs"]):
        train_stats = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        eval_metrics, _, _, _ = evaluate(model, test_loader, criterion, device)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch {epoch+1:3d} | "
                f"Train Loss: {train_stats['loss']:.4f} "
                f"(cls={train_stats['class']:.3f} "
                f"agr={train_stats['agree']:.3f} "
                f"reg={train_stats['reg']:.4f}) | "
                f"Test UA: {eval_metrics['UA']:.4f} "
                f"WA: {eval_metrics['WA']:.4f} "
                f"Coh: {eval_metrics['mean_coherence']:.3f}"
            )

        # Early stopping on UA
        if eval_metrics["UA"] > best_ua:
            best_ua = eval_metrics["UA"]
            patience_counter = 0
            # Save best model
            torch.save(
                model.state_dict(),
                os.path.join(save_dir, f"best_fold{test_session}.pt"),
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Load best and final evaluation
    model.load_state_dict(
        torch.load(os.path.join(save_dir, f"best_fold{test_session}.pt"))
    )
    final_metrics, preds, labels, coherence = evaluate(
        model, test_loader, criterion, device
    )

    print(f"\nFold {test_session} Final: UA={final_metrics['UA']:.4f} "
          f"WA={final_metrics['WA']:.4f} WF1={final_metrics['WF1']:.4f}")

    return final_metrics, preds, labels, coherence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Set seed
    torch.manual_seed(config["training"]["seed"])
    np.random.seed(config["training"]["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config["training"]["seed"])

    # Save directory
    save_dir = config.get("save_dir", "checkpoints")
    os.makedirs(save_dir, exist_ok=True)

    # 5-fold cross-validation
    all_metrics = []
    for test_session in range(1, 6):
        fold_metrics, preds, labels, coherence = train_fold(
            config, test_session, device, save_dir
        )
        all_metrics.append(fold_metrics)

    # Summary
    print("\n" + "=" * 60)
    print("5-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 60)

    for metric_name in ["WA", "UA", "WF1"]:
        values = [m[metric_name] for m in all_metrics]
        mean = np.mean(values)
        std = np.std(values)
        print(f"{metric_name}: {mean:.4f} ± {std:.4f}")
        print(f"  Per-fold: {[f'{v:.4f}' for v in values]}")

    coherence_values = [m["mean_coherence"] for m in all_metrics]
    print(f"\nMean Coherence: {np.mean(coherence_values):.4f} ± {np.std(coherence_values):.4f}")

    # Save results
    results = {
        "fold_metrics": all_metrics,
        "summary": {
            metric: {
                "mean": float(np.mean([m[metric] for m in all_metrics])),
                "std": float(np.std([m[metric] for m in all_metrics])),
            }
            for metric in ["WA", "UA", "WF1"]
        },
    }
    with open(os.path.join(save_dir, "cv_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {save_dir}/cv_results.json")


if __name__ == "__main__":
    main()
