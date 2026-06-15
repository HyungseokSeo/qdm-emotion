"""Evaluation for the L_agree ablation: compute L_agree value of
trained phases and mean off-diagonal on agreement-condition utterances.

Reports both for the main-results model (lambda_agree=0.1) and the
ablation model (lambda_agree=0.0), across all 5 LOSO folds.
"""

import argparse
import json
import torch
import numpy as np
from pathlib import Path

from qdm.models.full_model import FullModel        # adapt to your actual import
from qdm.data.iemocap import IEMOCAPDataset
from qdm.utils.coherence import compute_coherence  # adapt to your actual import


def compute_l_agree(model, M=3, d=4):
    """L_agree as defined in Eq. (6): squared magnitude of the average
    phase-exponential sum, summed over distinct (i,j) pairs.
    """
    phases = model.learned_phases()  # shape (M, d), in [0, 2pi)
    total = 0.0
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            diff = phases[:, i] - phases[:, j]
            avg = torch.mean(torch.exp(1j * diff))
            total += (avg.abs() ** 2).item()
    return total


def mean_offdiag_on_agreement_utterances(model, dataloader, device):
    """Mean of sum_{i!=j} |rho_ij| over test utterances where all
    annotators agreed (A(x) = 0).
    """
    model.eval()
    offdiags = []
    with torch.no_grad():
        for batch in dataloader:
            audio, visual, text, label, ambiv = (
                batch['audio'].to(device),
                batch['visual'].to(device),
                batch['text'].to(device),
                batch['label'],
                batch['ambivalence'],
            )
            rho = model(audio, visual, text)  # complex (B, d, d)
            offdiag = compute_coherence(rho)  # (B,) scalar per utterance
            # keep only A(x) = 0 utterances
            mask = (ambiv == 0)
            offdiags.append(offdiag[mask].cpu().numpy())
    offdiags = np.concatenate(offdiags)
    return float(offdiags.mean()), int(len(offdiags))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--main_ckpt_dir', default='checkpoints/')
    parser.add_argument('--ablation_ckpt_dir', default='checkpoints_ablation/')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    results = {'main': {}, 'ablation': {}}

    for run_name, ckpt_dir in [('main', args.main_ckpt_dir),
                                ('ablation', args.ablation_ckpt_dir)]:
        for fold in range(1, 6):
            ckpt_path = Path(ckpt_dir) / f'best_fold{fold}.pt'
            if not ckpt_path.exists():
                print(f"Missing: {ckpt_path}")
                continue
            ckpt = torch.load(ckpt_path, map_location=args.device)

            model = FullModel(d=4, M=3).to(args.device)
            model.load_state_dict(ckpt['model_state_dict'])

            l_agree_value = compute_l_agree(model)

            test_loader = IEMOCAPDataset.loso_fold(fold, split='test').loader(batch_size=32)
            mean_offdiag, n_agree = mean_offdiag_on_agreement_utterances(
                model, test_loader, args.device
            )

            results[run_name][f'fold{fold}'] = {
                'l_agree': l_agree_value,
                'mean_offdiag_on_agreement': mean_offdiag,
                'n_agreement_utterances': n_agree,
            }
            print(f"{run_name} fold {fold}: "
                  f"L_agree = {l_agree_value:.4f}, "
                  f"mean |rho_ij| on agreement (n={n_agree}) = {mean_offdiag:.4f}")

    with open('ablation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nSaved: ablation_results.json")


if __name__ == '__main__':
    main()
