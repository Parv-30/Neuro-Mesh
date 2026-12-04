"""Offline pretraining for the GRU forecaster -> pretrained_gru.pt.

Runs the real simulator (with injected faults and collusion) through the
real trust/feature pipeline via benchmark/ml_eval.py, then trains one
model on every agent history. Seeds 100+ are used here; the scorecard
evaluates on seeds 0-9, so pretraining never sees evaluation runs.

    python services/trust_forecast/pretrain.py [--seeds 36]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRETRAIN_SEED_OFFSET = 100
VALIDATION_SEED_OFFSET = 200
VALIDATION_SEEDS = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=36)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--restarts", type=int, default=3)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("ml_eval", ROOT / "benchmark" / "ml_eval.py")
    ml_eval = importlib.util.module_from_spec(spec)
    sys.modules["ml_eval"] = ml_eval
    spec.loader.exec_module(ml_eval)
    import gru  # same module ml_eval put on sys.path

    sequences = []
    for seed in range(PRETRAIN_SEED_OFFSET, PRETRAIN_SEED_OFFSET + args.seeds):
        sequences += [tr.vectors for tr in ml_eval.simulate(seed).values()]
    validation = []
    for seed in range(VALIDATION_SEED_OFFSET, VALIDATION_SEED_OFFSET + VALIDATION_SEEDS):
        validation += [tr.vectors for tr in ml_eval.simulate(seed).values()]

    best, best_mae = None, float("inf")
    for restart in range(args.restarts):
        model = gru.pretrain(sequences, epochs=args.epochs, shuffle_seed=restart)
        mae = validation_mae(gru, model, validation)
        print(f"restart {restart}: validation MAE {mae:.4f}")
        if mae < best_mae:
            best, best_mae = model, mae
    torch.save(best.state_dict(), gru.PRETRAINED_PATH)
    print(f"saved {gru.PRETRAINED_PATH} from {len(sequences)} agent histories (validation MAE {best_mae:.4f})")


def validation_mae(gru, model, sequences) -> float:
    errs = []
    for seq in sequences:
        for end in range(gru.SEQUENCE_LENGTH, len(seq) - gru.HORIZON_K + 1):
            pred = gru.predict(model, seq[end - gru.SEQUENCE_LENGTH : end])
            errs.append(abs(pred.mean - seq[end + gru.HORIZON_K - 1][gru.TRUST_SCORE_INDEX]))
    return sum(errs) / len(errs)

if __name__ == "__main__":
    main()
