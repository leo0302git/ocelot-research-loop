"""Return only test mF1 for one frozen candidate and its validation threshold."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch

from experiment import ground_truth, load_challenge_eval, predict, sample_ids, score_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = run / "test_score.json"
    if result.exists():
        print(result.read_text(), flush=True)
        return
    snapshot = run / "candidate"
    spec = importlib.util.spec_from_file_location("frozen_v3_model", snapshot / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((snapshot / "config.json").read_text())
    threshold = json.loads((run / "metrics.json").read_text())["best_threshold"]
    ids = sample_ids("test")
    assert len(ids) == 126, f"expected 126 test images, found {len(ids)}"
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = module.build_model(config).to(device)
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
    points = predict(model, ids, config, device, split="test")
    points = [point for point in points if point["probability"] >= threshold]
    scores, _ = score_predictions(points, ground_truth(ids, split="test"), load_challenge_eval())
    temporary = result.with_suffix(".tmp")
    temporary.write_text(json.dumps({"mF1": scores["mF1"]}))
    temporary.replace(result)
    print(f"test mF1={scores['mF1']:.5f}", flush=True)


if __name__ == "__main__":
    main()
