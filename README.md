# QDM-Emotion

Code for the paper:

**Density-Matrix Representation for Multimodal Emotional Ambivalence**
Hyungseok Seo, Sung-Jin Kim
Chungbuk National University · Department of Computer Engineering
Submitted to *Pattern Recognition Letters*, 2026.

This repository contains the implementation of a density-matrix output
representation for multimodal emotion classification, along with the
evaluation pipeline on IEMOCAP described in the paper.

## Overview

We propose replacing the softmax output of a multimodal emotion
classifier with a density matrix whose off-diagonal coherence is
derived from cross-modal disagreement among modality-specific
predictions. The off-diagonal magnitudes provide a structured,
per-emotion-pair signal that classical probability distributions cannot
express — formally distinguishing *emotional ambivalence* from
*predictive uncertainty*.

Key empirical findings on IEMOCAP (4-class, *N*=4,319):

- Pooled CAC = +0.081, *p* < 10⁻⁷
- Plutchik adjacency Spearman = −0.77 across six emotion pairs (95% bootstrap CI [−1.00, 0.00])
- AUC_amb = 0.538 ± 0.039 across five LOSO folds
- Ablation: removing the agreement regularizer increases L_agree by 2.33× and mean coherence by 22%, while classification accuracy is preserved (Table 4 of the paper)

See the paper for full details.

## Repository structure

```
qdm-emotion/
├── qdm/                          # Model code
│   ├── data/
│   │   ├── iemocap.py            # Dataset class
│   │   └── preprocessing.py      # Label mapping
│   ├── models/
│   │   ├── density_matrix.py     # Core density-matrix construction
│   │   ├── heads.py              # Per-modality MLP heads
│   │   └── full_model.py         # End-to-end model
│   ├── losses.py                 # L_class + L_agree + L_reg
│   └── utils/
│       ├── metrics.py            # CAC, AUC_amb, standard classification
│       └── coherence.py          # l1 coherence and related
├── scripts/
│   ├── train.py                  # Five-fold LOSO training
│   ├── evaluate.py               # Per-fold and pooled evaluation
│   ├── analyze_plutchik.py       # Pair-wise coherence vs VA distance
│   └── eval_ablation.py          # Ablation: L_agree on trained phases
├── configs/
│   ├── default.yaml              # Main hyperparameters (lambda_agree = 0.1)
│   └── ablation_no_agree.yaml    # Ablation hyperparameters (lambda_agree = 0.0)
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

### Requirements

- Python 3.10
- PyTorch 2.x
- CUDA-capable GPU recommended (we used NVIDIA GTX TITAN X, 12 GB)
- ~30 GB disk space for intermediate features

### Install

```bash
git clone https://github.com/HyungseokSeo/qdm-emotion.git
cd qdm-emotion
python -m venv qdm-e-env
source qdm-e-env/bin/activate
pip install -r requirements.txt
```

### Data

The IEMOCAP dataset is **not included** in this repository. It must be
obtained separately from USC SAIL under their license terms
(<https://sail.usc.edu/iemocap/>). After obtaining the dataset, place
it at `data/IEMOCAP_full_release/` or update `configs/default.yaml`.

You also need:
- **OpenSMILE** for eGeMAPSv02 audio feature extraction
- **OpenFace 2.0** for visual Action Unit extraction
- **ffmpeg** for video preprocessing

We provide preprocessing scripts (see below) but the user is responsible
for installing these external tools.

## Reproducing the paper

### 1. Preprocess IEMOCAP

```bash
# Audio: extract eGeMAPSv02 features (88-dim)
python scripts/extract_audio_features.py

# Visual: crop dialog videos into left/right halves, run OpenFace,
#         aggregate AUs to 68-dim per-utterance vectors
bash scripts/extract_visual_features.sh

# Text: extract RoBERTa-base [CLS] embeddings (768-dim)
python scripts/extract_text_features.py

# Parse annotator labels (per-evaluator emotion lists)
python scripts/extract_annotator_labels.py

# Build the trimodal four-class manifest
python scripts/build_manifest.py

# Convert to the monolithic format used by the dataset class
python scripts/convert_to_processed.py
```

After these steps you should have ~4,319 trimodal four-class utterances
in `data/processed/`.

### 2. Train

```bash
PYTHONPATH=. python scripts/train.py --config configs/default.yaml
```

This runs five-fold leave-one-session-out cross-validation. Each fold
trains for up to 100 epochs with early stopping (patience 15);
approximately 5–10 minutes per fold on a single GTX TITAN X.

Checkpoints are saved as `checkpoints/best_fold{1..5}.pt`.

### 3. Evaluate

```bash
PYTHONPATH=. python scripts/evaluate.py --config configs/default.yaml
```

Produces:
- Per-fold and pooled standard classification metrics (WA, UA, WF1)
- Per-fold and pooled Coherence–Ambivalence Correlation (CAC) with
  bootstrap 95% confidence intervals
- Per-fold AUC_amb (binary disagreement discrimination)
- Figures saved to `figures/`

### 4. Plutchik adjacency analysis

```bash
PYTHONPATH=. python scripts/analyze_plutchik.py --config configs/default.yaml
```

Computes mean off-diagonal magnitude per emotion pair and correlates
against Russell valence–arousal distance.

### 5. Ablation (regularizer is necessary)

```bash
# Train with lambda_agree = 0
PYTHONPATH=. python scripts/train.py --config configs/ablation_no_agree.yaml

# Compare L_agree of trained phases between main and ablation models
PYTHONPATH=. python scripts/eval_ablation.py
```

Reproduces Table 4 of the paper, showing that removing the agreement
regularizer increases L_agree on trained phases by 2.33× while
classification accuracy is preserved.

## Key hyperparameters

The default configuration is in `configs/default.yaml`. The
most important values:

| Parameter | Value | Notes |
|---|---|---|
| `batch_size` | 32 | |
| `lr` | 1e-4 | AdamW |
| `weight_decay` | 1e-5 | |
| `epochs` | 100 | with cosine schedule, 5 warmup |
| `patience` | 15 | early stopping on test UA |
| `seed` | 42 | |
| `lambda_agree` | 0.1 | weight for L_agree (set to 0.0 for ablation) |
| `lambda_reg` | 0.01 | weight for coherence-magnitude regularizer |
| `coherence_max` | 2.0 | soft cap for L_reg |
| `hidden_dim` | 256 | first hidden layer of modality heads |
| `hidden_dim2` | 128 | second hidden layer |
| `dropout` | 0.3 | on both hidden layers |
| `use_learned_phases` | true | (required for *d* > *M*) |

## Citation

If you find this code useful, please cite:

```bibtex
@article{seo2026qdm,
  title  = {Density-Matrix Representation for Multimodal Emotional Ambivalence},
  author = {Seo, Hyungseok and Kim, Sung-Jin},
  journal = {Pattern Recognition Letters},
  year   = {2026},
  note   = {Under review}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Contact

For questions about the paper or code, contact Hyungseok Seo at
[henry@chungbuk.ac.kr](mailto:henry@chungbuk.ac.kr).
