"""
Plutchik-adjacency analysis for QDM-Emotion.

Tests the prediction from Section 3.5 (Connection to Emotion Theory):
coherence should be stronger between psychologically adjacent emotion pairs
than between distant pairs.

For each fold's checkpoint, recomputes the density matrix on the held-out
test set, averages |rho_ij| per emotion pair across all utterances, and
ranks the 6 unique off-diagonal pairs by mean magnitude. The ranking is
compared against Russell valence-arousal distance using Spearman correlation.

Emotion integer convention (matches qdm/data/preprocessing.py):
    0 = happy, 1 = sad, 2 = angry, 3 = neutral

Approximate Russell valence-arousal coordinates (Russell 1980, plus
standard affective-norm aggregations):
    happy   : (+0.8, +0.5)
    sad     : (-0.7, -0.3)
    angry   : (-0.6, +0.7)
    neutral : ( 0.0,  0.0)

The prediction is a NEGATIVE Spearman correlation between VA distance and
mean |rho_ij|.

Run:
    PYTHONPATH=. python scripts/analyze_plutchik.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import stats
from torch.utils.data import DataLoader

from qdm.data.iemocap import IEMOCAPDataset
from qdm.models.full_model import QDMEmotionModel

REPO_ROOT = Path.cwd()
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
OUTPUT_PATH = REPO_ROOT / "checkpoints" / "plutchik_results.json"

EMOTION_NAMES = ["happy", "sad", "angry", "neutral"]
VA_COORDS = {
    "happy":   (+0.8, +0.5),
    "sad":     (-0.7, -0.3),
    "angry":   (-0.6, +0.7),
    "neutral": ( 0.0,  0.0),
}

# All 6 unique off-diagonal pairs for d=4.
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def va_distance(i: int, j: int) -> float:
    """Euclidean distance in Russell VA space between emotions i and j."""
    vi, ai = VA_COORDS[EMOTION_NAMES[i]]
    vj, aj = VA_COORDS[EMOTION_NAMES[j]]
    return float(np.sqrt((vi - vj) ** 2 + (ai - aj) ** 2))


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
def collect_offdiagonals(
    model: QDMEmotionModel,
    test_loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Returns array shape [N_utterances, 4, 4] of |rho_ij|."""
    model.eval()
    all_mags = []
    for batch in test_loader:
        out = model(
            batch["audio_feat"].to(device),
            batch["visual_feat"].to(device),
            batch["text_feat"].to(device),
        )
        rr = out["rho_real"].cpu().numpy()
        ri = out["rho_imag"].cpu().numpy()
        mag = np.sqrt(rr ** 2 + ri ** 2)  # [B, 4, 4]
        all_mags.append(mag)
    return np.concatenate(all_mags, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print()

    processed_dir = config["data"]["processed_dir"]

    # Print the predicted ranking by VA distance
    pair_distances = [(pair, va_distance(*pair)) for pair in PAIRS]
    pair_distances.sort(key=lambda x: x[1])
    print("Predicted ranking (closest VA pair first):")
    for pair, d in pair_distances:
        i, j = pair
        print(f"  {EMOTION_NAMES[i]:>8} -- {EMOTION_NAMES[j]:<8}  VA dist = {d:.3f}")
    print()

    # Per-fold off-diagonal collection
    fold_pair_means: dict[int, dict[tuple[int, int], float]] = {}

    for fold_idx, test_session in enumerate([1, 2, 3, 4, 5], start=1):
        ckpt = CHECKPOINT_DIR / f"best_fold{fold_idx}.pt"
        if not ckpt.is_file():
            print(f"[skip] {ckpt} not found")
            continue
        test_dataset = IEMOCAPDataset(processed_dir, sessions=[test_session])
        test_loader = DataLoader(
            test_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False, num_workers=2, pin_memory=True,
        )
        model = build_model(config, device)
        state = torch.load(ckpt, map_location=device)
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        elif isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)

        mag = collect_offdiagonals(model, test_loader, device)  # [N, 4, 4]
        pair_means: dict[tuple[int, int], float] = {}
        for (i, j) in PAIRS:
            pair_means[(i, j)] = float(mag[:, i, j].mean())
        fold_pair_means[fold_idx] = pair_means

        # Per-fold report
        print(f"Fold {fold_idx} (test session {test_session}, n={len(test_dataset)}):")
        for pair, mean_val in sorted(pair_means.items(), key=lambda x: -x[1]):
            i, j = pair
            print(f"  |rho_{i}{j}| = {mean_val:.4f}  ({EMOTION_NAMES[i]:>8}--{EMOTION_NAMES[j]:<8})")
        print()

    # Pool across folds
    print("=" * 60)
    print("POOLED (mean across folds)")
    print("=" * 60)
    pooled_means: dict[tuple[int, int], float] = {}
    for pair in PAIRS:
        vals = [fold_pair_means[f][pair]
                for f in fold_pair_means if pair in fold_pair_means[f]]
        if vals:
            pooled_means[pair] = float(np.mean(vals))

    # Spearman correlation between VA distance and pooled mean magnitude
    distances = [va_distance(*p) for p in PAIRS]
    magnitudes = [pooled_means[p] for p in PAIRS]
    rho, p_value = stats.spearmanr(distances, magnitudes)

    print(f"\n{'Pair':<22}{'VA dist':>10}{'|rho_ij|':>12}")
    print("-" * 44)
    for pair in sorted(PAIRS, key=lambda p: va_distance(*p)):
        i, j = pair
        label = f"{EMOTION_NAMES[i]:>8} -- {EMOTION_NAMES[j]:<8}"
        print(f"{label:<22}{va_distance(*pair):>10.3f}{pooled_means[pair]:>12.4f}")

    print()
    print(f"Spearman rho (VA distance vs |rho_ij|): {rho:+.4f}  (p = {p_value:.4f})")
    print(f"  Theory predicts NEGATIVE correlation "
          f"(closer pairs -> higher coherence)")
    if rho < 0 and p_value < 0.05:
        print(f"  RESULT: prediction supported (significant negative correlation)")
    elif rho < 0:
        print(f"  RESULT: directionally consistent, not significant at p<0.05")
    else:
        print(f"  RESULT: prediction NOT supported (correlation is positive or zero)")

    # Save
    summary = {
        "predicted_ranking": [
            {"pair": [int(p[0]), int(p[1])],
             "labels": [EMOTION_NAMES[p[0]], EMOTION_NAMES[p[1]]],
             "va_distance": va_distance(*p)}
            for p in sorted(PAIRS, key=lambda x: va_distance(*x))
        ],
        "fold_pair_means": {
            str(f): {f"{p[0]}-{p[1]}": v for p, v in pms.items()}
            for f, pms in fold_pair_means.items()
        },
        "pooled_pair_means": {
            f"{p[0]}-{p[1]}": v for p, v in pooled_means.items()
        },
        "spearman_rho": float(rho),
        "spearman_p_value": float(p_value),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
