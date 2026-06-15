"""
Full evaluation script for QDM-Emotion.

For each of the 5 CV folds:
  - load the best checkpoint (checkpoints/best_fold{N}.pt)
  - predict on the held-out test session
  - compute WA, UA, WF1
  - compute per-sample coherence values
  - compute annotator-derived ambivalence scores A(x)
  - compute the headline novel metrics: CAC and AUC_amb

After all folds:
  - aggregate WA/UA/WF1 with mean +/- std (already in cv_results.json)
  - pool per-sample coherence + ambivalence across folds for the final CAC
    (one combined Spearman correlation over the entire dataset, the way
     the paper reports it)
  - aggregate AUC_amb across folds
  - write evaluation_results.json
  - produce figures/coherence_vs_ambivalence.png (the key plot)
  - produce figures/confusion_matrix.png
  - produce figures/example_rho_heatmaps.png (top-K most ambivalent samples)

Run:
    python scripts/evaluate.py --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qdm.data.iemocap import IEMOCAPDataset
from qdm.models.full_model import QDMEmotionModel
from qdm.utils.metrics import (
    standard_metrics,
    coherence_ambivalence_correlation,
    ambivalence_detection_auc,
    annotator_ambivalence_score,
    categorize_samples,
)


REPO_ROOT = Path.cwd()
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
FIGURE_DIR = REPO_ROOT / "figures"
RESULTS_PATH = REPO_ROOT / "checkpoints" / "evaluation_results.json"


def build_model(config: dict, device: torch.device) -> QDMEmotionModel:
    return QDMEmotionModel(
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


@torch.no_grad()
def evaluate_fold(
    model: QDMEmotionModel,
    test_loader: DataLoader,
    device: torch.device,
) -> dict:
    """Run model on test loader; return per-sample predictions, coherence,
    rho_real, rho_imag, labels, utterance_ids."""
    model.eval()

    all_preds = []
    all_labels = []
    all_coherence = []
    all_rho_real = []
    all_rho_imag = []
    all_utt_ids = []
    all_test_indices = []  # index into the test_dataset for joining annotators

    for batch_idx, batch in enumerate(test_loader):
        audio = batch["audio_feat"].to(device)
        visual = batch["visual_feat"].to(device)
        text = batch["text_feat"].to(device)
        labels = batch["label"].numpy()
        utt_ids = batch["utterance_id"]  # list of strings (from default_collate)

        out = model(audio, visual, text)
        preds = out["predictions"].argmax(dim=-1).cpu().numpy()
        coherence = out["coherence"].cpu().numpy()
        rho_real = out["rho_real"].cpu().numpy()
        rho_imag = out["rho_imag"].cpu().numpy()

        all_preds.append(preds)
        all_labels.append(labels)
        all_coherence.append(coherence)
        all_rho_real.append(rho_real)
        all_rho_imag.append(rho_imag)
        if isinstance(utt_ids, (list, tuple)):
            all_utt_ids.extend(list(utt_ids))
        else:
            all_utt_ids.extend([str(x) for x in utt_ids])

    return {
        "preds": np.concatenate(all_preds),
        "labels": np.concatenate(all_labels),
        "coherence": np.concatenate(all_coherence),
        "rho_real": np.concatenate(all_rho_real, axis=0),
        "rho_imag": np.concatenate(all_rho_imag, axis=0),
        "utt_ids": all_utt_ids,
    }


def plot_coherence_vs_ambivalence(
    coherence: np.ndarray,
    ambivalence: np.ndarray,
    cac: float,
    p_value: float,
    out_path: Path,
) -> None:
    """Headline figure for the paper: per-sample coherence (x) vs annotator
    ambivalence score (y), with the Spearman rho annotated."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(coherence, ambivalence, alpha=0.3, s=10, edgecolor="none")
    ax.set_xlabel(r"$l_1$-coherence $C_{l_1}(\rho)$")
    ax.set_ylabel(r"Annotator ambivalence $A(x)$")
    ax.set_title(
        f"Coherence vs. annotator ambivalence\n"
        f"Spearman $\\rho={cac:.3f}$  (p={p_value:.2e}, N={len(coherence)})"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, names: list, out_path: Path) -> None:
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalized)")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_rho_heatmaps(
    rho_real: np.ndarray,
    rho_imag: np.ndarray,
    coherence: np.ndarray,
    ambivalence: np.ndarray,
    utt_ids: list,
    names: list,
    out_path: Path,
    top_k: int = 6,
) -> None:
    """Show the |rho| heatmap for the top-K most-ambivalent samples
    (high A(x), high coherence). These are the qualitative examples
    that motivate the paper's interpretability claim."""
    # Pick samples high in both ambivalence and coherence.
    rank_score = ambivalence + coherence / max(coherence.max(), 1e-6)
    order = np.argsort(-rank_score)[:top_k]

    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    axes = axes.flatten()
    for ax, idx in zip(axes, order):
        mag = np.sqrt(rho_real[idx] ** 2 + rho_imag[idx] ** 2)
        im = ax.imshow(mag, cmap="viridis", vmin=0, vmax=mag.max())
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=7)
        ax.set_yticklabels(names, fontsize=7)
        ax.set_title(
            f"{utt_ids[idx]}\nC={coherence[idx]:.2f}  A={ambivalence[idx]:.2f}",
            fontsize=8,
        )
    fig.suptitle(r"Top-6 high-ambivalence samples: $|\rho_{ij}|$", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--ambivalence_threshold", type=float, default=None,
        help="Override eval.ambivalence_threshold (default: from config)",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    threshold = (
        args.ambivalence_threshold
        if args.ambivalence_threshold is not None
        else config["evaluation"]["ambivalence_threshold"]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Ambivalence threshold tau_1: {threshold}")
    print()

    processed_dir = config["data"]["processed_dir"]

    # Per-fold accumulators
    fold_results = []
    pool_coherence = []
    pool_ambivalence = []
    pool_categories = []
    pool_preds = []
    pool_labels = []
    fold1_rho_real = None  # cached for the heatmap figure
    fold1_rho_imag = None
    fold1_utt_ids = None
    fold1_coh = None
    fold1_amb = None

    for fold_idx, test_session in enumerate([1, 2, 3, 4, 5], start=1):
        print("=" * 60)
        print(f"FOLD {fold_idx}: Test session = {test_session}")
        print("=" * 60)

        test_dataset = IEMOCAPDataset(processed_dir, sessions=[test_session])
        test_loader = DataLoader(
            test_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

        # Build model and load this fold's checkpoint
        model = build_model(config, device)
        ckpt_path = CHECKPOINT_DIR / f"best_fold{fold_idx}.pt"
        if not ckpt_path.is_file():
            print(f"  [skip] checkpoint not found: {ckpt_path}")
            continue
        state = torch.load(ckpt_path, map_location=device)
        # Try both common conventions: raw state_dict or wrapped dict
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        elif isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)

        res = evaluate_fold(model, test_loader, device)
        std = standard_metrics(res["labels"], res["preds"])
        print(f"  WA={std['WA']:.4f}  UA={std['UA']:.4f}  WF1={std['WF1']:.4f}")

        # Annotator ambivalence for this fold's test samples.
        # test_dataset.annotator_labels is index-aligned with res['preds']
        # because evaluate_fold iterates in DataLoader order with shuffle=False.
        ann_labels = test_dataset.get_annotator_labels()
        A = annotator_ambivalence_score(ann_labels)
        cats = categorize_samples(ann_labels, threshold=threshold)

        # CAC for this fold (only over samples with at least 2 annotators)
        valid = np.array([len(a) >= 2 for a in ann_labels])
        if valid.sum() >= 30:
            cac_d = coherence_ambivalence_correlation(
                res["coherence"][valid], A[valid]
            )
            print(f"  CAC (n={int(valid.sum())}): rho={cac_d['CAC']:.4f} "
                  f"p={cac_d['p_value']:.2e}  CI=[{cac_d['CI_95_low']:.3f}, {cac_d['CI_95_high']:.3f}]")
        else:
            cac_d = {"CAC": float("nan"), "p_value": float("nan")}
            print(f"  CAC: insufficient annotators (n={int(valid.sum())})")

        # AUC_amb (ambivalent=1 vs ambiguous=0)
        auc = ambivalence_detection_auc(res["coherence"], cats)
        print(f"  AUC_amb: {auc:.4f}"
              f"  (ambivalent={int((cats==1).sum())}, ambiguous={int((cats==0).sum())})")

        fold_results.append({
            "fold": fold_idx,
            "test_session": test_session,
            "WA": std["WA"],
            "UA": std["UA"],
            "WF1": std["WF1"],
            "CAC": cac_d.get("CAC", float("nan")),
            "CAC_p_value": cac_d.get("p_value", float("nan")),
            "AUC_amb": auc,
            "n_test": len(res["preds"]),
            "n_with_annotators": int(valid.sum()),
            "n_ambivalent": int((cats == 1).sum()),
            "n_ambiguous": int((cats == 0).sum()),
        })

        # Pool for the overall CAC / AUC reported in the paper
        pool_coherence.append(res["coherence"][valid])
        pool_ambivalence.append(A[valid])
        pool_categories.append(cats)
        pool_preds.append(res["preds"])
        pool_labels.append(res["labels"])

        # Cache fold 1 outputs for the heatmap figure
        if fold_idx == 1:
            fold1_rho_real = res["rho_real"]
            fold1_rho_imag = res["rho_imag"]
            fold1_utt_ids = res["utt_ids"]
            fold1_coh = res["coherence"]
            fold1_amb = A

    # ---- Pooled metrics ----
    print()
    print("=" * 60)
    print("POOLED METRICS (across folds)")
    print("=" * 60)
    pool_coh = np.concatenate(pool_coherence) if pool_coherence else np.array([])
    pool_amb = np.concatenate(pool_ambivalence) if pool_ambivalence else np.array([])
    pool_cat = np.concatenate(pool_categories) if pool_categories else np.array([])
    pool_pred = np.concatenate(pool_preds) if pool_preds else np.array([])
    pool_lab = np.concatenate(pool_labels) if pool_labels else np.array([])

    pooled_cac = coherence_ambivalence_correlation(pool_coh, pool_amb)
    print(f"Pooled CAC (n={len(pool_coh)}): "
          f"rho={pooled_cac['CAC']:.4f}  p={pooled_cac['p_value']:.2e}  "
          f"CI=[{pooled_cac['CI_95_low']:.3f}, {pooled_cac['CI_95_high']:.3f}]")

    # AUC_amb needs the categories aligned with the coherence values that
    # weren't filtered by valid-annotator-count; we use the per-fold AUC means.
    aucs = [f["AUC_amb"] for f in fold_results if not np.isnan(f["AUC_amb"])]
    print(f"Mean AUC_amb (per-fold): {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")

    pooled_std = standard_metrics(pool_lab, pool_pred)
    print(f"Pooled WA={pooled_std['WA']:.4f}  UA={pooled_std['UA']:.4f}  "
          f"WF1={pooled_std['WF1']:.4f}")

    # ---- Figures ----
    names = ["happy", "sad", "angry", "neutral"]
    if len(pool_coh) > 0:
        plot_coherence_vs_ambivalence(
            pool_coh, pool_amb, pooled_cac["CAC"], pooled_cac["p_value"],
            FIGURE_DIR / "coherence_vs_ambivalence.png",
        )
        print(f"Wrote {FIGURE_DIR / 'coherence_vs_ambivalence.png'}")

    if len(pool_lab) > 0:
        plot_confusion(
            pool_lab, pool_pred, names, FIGURE_DIR / "confusion_matrix.png",
        )
        print(f"Wrote {FIGURE_DIR / 'confusion_matrix.png'}")

    if fold1_rho_real is not None and fold1_amb is not None:
        plot_rho_heatmaps(
            fold1_rho_real, fold1_rho_imag, fold1_coh, fold1_amb,
            fold1_utt_ids, names, FIGURE_DIR / "example_rho_heatmaps.png",
        )
        print(f"Wrote {FIGURE_DIR / 'example_rho_heatmaps.png'}")

    # ---- Save results ----
    summary = {
        "folds": fold_results,
        "pooled": {
            "WA": pooled_std["WA"],
            "UA": pooled_std["UA"],
            "WF1": pooled_std["WF1"],
            "CAC": pooled_cac["CAC"],
            "CAC_p_value": pooled_cac["p_value"],
            "CAC_CI_low": pooled_cac["CI_95_low"],
            "CAC_CI_high": pooled_cac["CI_95_high"],
            "AUC_amb_mean": float(np.mean(aucs)) if aucs else float("nan"),
            "AUC_amb_std": float(np.std(aucs)) if aucs else float("nan"),
            "n_pooled_for_CAC": len(pool_coh),
        },
        "ambivalence_threshold": threshold,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
