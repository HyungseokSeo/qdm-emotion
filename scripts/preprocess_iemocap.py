"""
IEMOCAP Preprocessing Script

Run once to extract and cache features.

Usage:
    python scripts/preprocess_iemocap.py \
        --iemocap_root /path/to/IEMOCAP_full_release \
        --output_dir data/processed
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from qdm.data.preprocessing import preprocess_and_save


def main():
    parser = argparse.ArgumentParser(description="Preprocess IEMOCAP")
    parser.add_argument(
        "--iemocap_root", type=str, required=True,
        help="Path to IEMOCAP_full_release directory"
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/processed",
        help="Output directory for cached features"
    )
    parser.add_argument(
        "--audio_model", type=str,
        default="facebook/hubert-large-ls960-ft",
        help="HuggingFace audio model"
    )
    parser.add_argument(
        "--text_model", type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-BERT model"
    )
    args = parser.parse_args()

    preprocess_and_save(
        iemocap_root=args.iemocap_root,
        output_dir=args.output_dir,
        audio_model=args.audio_model,
        text_model=args.text_model,
    )


if __name__ == "__main__":
    main()
