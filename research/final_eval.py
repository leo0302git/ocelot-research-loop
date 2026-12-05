"""Score one frozen OCELOT candidate on the public 126-image test split."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch

from experiment import ROOT, ground_truth, load_challenge_eval, predict, sample_ids, score_predictions


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = args.output_dir.resolve()
    snapshot = run_dir / "candidate"
    spec = importlib.util.spec_from_file_location("frozen_candidate_model", snapshot / "model.py")
    candidate_model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate_model)
    config = json.loads((snapshot / "config.json").read_text())
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        metrics_path = run_dir / "screen_metrics.json"
    val_metrics = json.loads(metrics_path.read_text())
    threshold = float(val_metrics["best_threshold"])
    existing = output_dir / "metrics_test.json"
    if existing.exists():
        record = json.loads(existing.read_text())
        if record["source_run"] != str(run_dir) or record["model_sha256"] != digest(run_dir / "model.pt"):
            raise RuntimeError("test result already exists for a different model")
        print(f"test already scored: mF1={record['scores']['mF1']:.4f}", flush=True)
        return
    ids = sample_ids("test")
    if len(ids) != 126:
        raise RuntimeError(f"expected 126 public test images, found {len(ids)}")
    device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(2)
    model = candidate_model.build_model(config).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    candidates = predict(model, ids, config, device, split="test")
    selected = [point for point in candidates if point["probability"] >= threshold]
    gt = ground_truth(ids, split="test")
    scores, _ = score_predictions(selected, gt, load_challenge_eval())
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pred_test.json").write_text(json.dumps({"type": "Multiple points", "points": selected}))
    (output_dir / "gt_test.json").write_text(json.dumps(gt))
    record = {"source_run": str(run_dir), "num_images": len(ids),
              "stage": val_metrics["stage"],
              "threshold_from_validation": threshold, "scores": scores,
              "model_sha256": digest(run_dir / "model.pt"),
              "candidate_sha256": digest(snapshot / "model.py"),
              "evaluator_sha256": digest(ROOT / "ocelot23algo-ori/evaluation/eval.py"),
              "metadata_sha256": digest(ROOT / "data/ocelot2023_v1.0.1/metadata.json")}
    temporary = output_dir / "metrics_test.json.tmp"
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(existing)
    print(f"test mF1={scores['mF1']:.4f} on {len(ids)} images", flush=True)


if __name__ == "__main__":
    main()
