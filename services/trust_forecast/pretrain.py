"""Offline pretraining for the GRU forecaster -> pretrained_gru.pt.

Runs the real simulator (with injected faults and collusion) through the
real trust/feature pipeline via benchmark/ml_eval.py, then trains one
model on every agent history. Seeds 100+ are used here; the scorecard
evaluates on seeds 0-9, so pretraining never sees evaluation runs.

    python services/trust_forecast/pretrain.py [--seeds 12]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRETRAIN_SEED_OFFSET = 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=150)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("ml_eval", ROOT / "benchmark" / "ml_eval.py")
    ml_eval = importlib.util.module_from_spec(spec)
    sys.modules["ml_eval"] = ml_eval
    spec.loader.exec_module(ml_eval)
    import gru  # same module ml_eval put on sys.path

    sequences = []
    for seed in range(PRETRAIN_SEED_OFFSET, PRETRAIN_SEED_OFFSET + args.seeds):
        sequences += [tr.vectors for tr in ml_eval.simulate(seed).values()]
    model = gru.pretrain(sequences, epochs=args.epochs)
    torch.save(model.state_dict(), gru.PRETRAINED_PATH)
    print(f"saved {gru.PRETRAINED_PATH} from {len(sequences)} agent histories")


if __name__ == "__main__":
    main()
