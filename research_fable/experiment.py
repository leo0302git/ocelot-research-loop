"""Train one OCELOT candidate and score it with the bundled challenge matcher."""

import argparse
import csv
import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import candidate.model as candidate_model


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ocelot2023_v1.0.1"
CANDIDATE = Path(__file__).resolve().parent / "candidate"
METADATA = json.loads((DATA / "metadata.json").read_text())["sample_pairs"]


def load_config(pilot):
    config = json.loads((CANDIDATE / "config.json").read_text())
    if pilot:
        config.update(size=128, epochs=1, batch_size=2, limit_train=8, limit_val=4)
    assert config["size"] % 4 == 0 and 64 <= config["size"] <= 768
    assert 1 <= config["epochs"] <= 80 and 1 <= config["batch_size"] <= 16
    assert config["width"] % 4 == 0 and 4 <= config["width"] <= 64
    assert 0 < config["learning_rate"] <= 0.01 and 0 < config["sigma"] <= 10
    assert 0 < config["pos_weight"] <= 1000
    assert config["peak_kernel"] % 2 == 1 and 3 <= config["peak_kernel"] <= 15
    assert 1 <= config["max_peaks_per_class"] <= 1000
    assert config["thresholds"] and all(0 < t < 1 for t in config["thresholds"])
    assert isinstance(config.get("tissue_context", False), bool)
    assert isinstance(config.get("tissue_aux", False), bool)
    assert 0 <= config.get("tissue_aux_weight", 0.0) <= 10
    assert not config.get("tissue_aux", False) or config.get("tissue_context", False)
    assert isinstance(config.get("tta_flips", False), bool)
    return config


def sample_ids(split, limit=None):
    ids = sorted(p.stem for p in (DATA / "images" / split / "cell").glob("*.jpg"))
    return ids[:limit] if limit else ids


def cell_points(split, sample_id):
    with (DATA / "annotations" / split / "cell" / f"{sample_id}.csv").open() as f:
        return [(int(x), int(y), int(cls)) for x, y, cls in csv.reader(f) if x]


def load_image(split, sample_id, size, tissue_context):
    with Image.open(DATA / "images" / split / "cell" / f"{sample_id}.jpg") as im:
        cell = np.asarray(im.convert("RGB").resize((size, size)), dtype=np.float32) / 255
    if not tissue_context:
        return cell
    with Image.open(DATA / "images" / split / "tissue" / f"{sample_id}.jpg") as im:
        width, height = im.size
        offset = METADATA[sample_id]
        cx = round((offset["patch_x_offset"] + 0.125) * width)
        cy = round((offset["patch_y_offset"] + 0.125) * height)
        tissue = im.convert("RGB").crop((cx - width // 4, cy - height // 4,
                                          cx + width // 4, cy + height // 4))
        tissue = np.asarray(tissue.resize((size, size)), dtype=np.float32) / 255
    return np.concatenate((cell, tissue), axis=2)


def load_tissue_mask(split, sample_id, size):
    with Image.open(DATA / "annotations" / split / "tissue" / f"{sample_id}.png") as im:
        width, height = im.size
        offset = METADATA[sample_id]
        cx = round((offset["patch_x_offset"] + 0.125) * width)
        cy = round((offset["patch_y_offset"] + 0.125) * height)
        crop = im.crop((cx - width // 4, cy - height // 4,
                        cx + width // 4, cy + height // 4))
        mask = np.asarray(crop.resize((size, size), Image.Resampling.NEAREST), dtype=np.int64)
    return np.where(mask == 255, 255, mask - 1)


class CellDataset(Dataset):
    def __init__(self, split, ids, size, sigma, augment=False, tissue_context=False, tissue_aux=False):
        self.split, self.ids, self.size, self.sigma = split, ids, size, sigma
        self.augment, self.tissue_context, self.tissue_aux = augment, tissue_context, tissue_aux

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sample_id = self.ids[index]
        image = load_image(self.split, sample_id, self.size, self.tissue_context)
        tissue_mask = load_tissue_mask(self.split, sample_id, self.size) if self.tissue_aux else None
        target = np.zeros((2, self.size, self.size), dtype=np.float32)
        radius = int(round(self.sigma * 3))
        for x, y, cls in cell_points(self.split, sample_id):
            cx = round((x + 0.5) * self.size / 1024 - 0.5)
            cy = round((y + 0.5) * self.size / 1024 - 0.5)
            x0, x1 = max(0, cx - radius), min(self.size, cx + radius + 1)
            y0, y1 = max(0, cy - radius), min(self.size, cy + radius + 1)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            peak = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * self.sigma ** 2))
            np.maximum(target[cls - 1, y0:y1, x0:x1], peak, out=target[cls - 1, y0:y1, x0:x1])
        if self.augment:
            if random.getrandbits(1):
                image, target = image[:, ::-1], target[:, :, ::-1]
                if tissue_mask is not None:
                    tissue_mask = tissue_mask[:, ::-1]
            if random.getrandbits(1):
                image, target = image[::-1], target[:, ::-1]
                if tissue_mask is not None:
                    tissue_mask = tissue_mask[::-1]
            if hasattr(candidate_model, "augment"):
                image, target, tissue_mask = candidate_model.augment(image, target, tissue_mask)
        item = (torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(target.copy()))
        return item + (torch.from_numpy(tissue_mask.copy()),) if tissue_mask is not None else item


def load_challenge_eval():
    path = ROOT / "ocelot23algo-ori/evaluation/eval.py"
    spec = importlib.util.spec_from_file_location("ocelot_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ground_truth(ids, split="val"):
    return {
        "type": "Multiple points",
        "num_images": len(ids),
        "points": [
            {"name": f"image_{i}", "point": [x, y, cls], "probability": 1.0}
            for i, sample_id in enumerate(ids)
            for x, y, cls in cell_points(split, sample_id)
        ],
    }


@torch.no_grad()
def predict(model, ids, config, device, split="val"):
    model.eval()
    result = []
    size = config["size"]
    kernel = config["peak_kernel"]
    floor = min(config["thresholds"])
    for i, sample_id in enumerate(ids):
        image = load_image(split, sample_id, size, config.get("tissue_context", False))
        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        output = model(tensor)
        scores = (output[0] if isinstance(output, tuple) else output).sigmoid()[0]
        if config.get("tta_flips", False):
            for dims in ((-1,), (-2,), (-2, -1)):
                output = model(tensor.flip(dims))
                scores += (output[0] if isinstance(output, tuple) else output).sigmoid()[0].flip(dims)
            scores /= 4
        local_max = F.max_pool2d(scores.unsqueeze(0), kernel, stride=1, padding=kernel // 2)[0]
        for cls in range(2):
            ys, xs = torch.where((scores[cls] == local_max[cls]) & (scores[cls] >= floor))
            values = scores[cls, ys, xs]
            if len(values) > config["max_peaks_per_class"]:
                chosen = values.topk(config["max_peaks_per_class"]).indices
                ys, xs, values = ys[chosen], xs[chosen], values[chosen]
            for y, x, score in zip(ys.tolist(), xs.tolist(), values.tolist()):
                point = [min(1023, round((x + 0.5) * 1024 / size - 0.5)),
                         min(1023, round((y + 0.5) * 1024 / size - 0.5)), cls + 1]
                result.append({"name": f"image_{i}", "point": point, "probability": float(score)})
    return result


def score_predictions(points, gt, evaluator):
    evaluator._check_validity(points)
    preds, truths = evaluator._convert_format(points, gt["points"], gt["num_images"])
    samples = evaluator._preprocess_distance_and_confidence(preds, truths)
    scores = {}
    for cls, name in evaluator.CLS_IDX_TO_NAME.items():
        precision, recall, f1 = evaluator._calc_scores(samples, cls, evaluator.DISTANCE_CUTOFF)
        scores[name] = {"precision": precision, "recall": recall, "f1": f1}
    scores["mF1"] = sum(scores[name]["f1"] for name in evaluator.CLS_IDX_TO_NAME.values()) / 2
    return scores, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="One tiny run to verify the pipeline")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--stage", choices=("full", "screen"), default="full")
    parser.add_argument("--epochs-override", type=int)
    args = parser.parse_args()
    config = load_config(args.pilot)
    target_epochs = args.epochs_override or config["epochs"]
    if not 1 <= target_epochs <= config["epochs"]:
        parser.error("epochs override must be between 1 and config epochs")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = "mps" if args.device == "auto" and torch.backends.mps.is_available() else args.device
    if device == "auto":
        device = "cpu"
    train_ids = sample_ids("train", config.get("limit_train"))
    val_ids = sample_ids("val", config.get("limit_val"))
    loader = DataLoader(CellDataset("train", train_ids, config["size"], config["sigma"],
                                    augment=True, tissue_context=config.get("tissue_context", False),
                                    tissue_aux=config.get("tissue_aux", False)),
                        batch_size=config["batch_size"], shuffle=True, num_workers=0)
    model = candidate_model.build_model(config).to(device)
    optimizer = (candidate_model.build_optimizer(model, config)
                 if hasattr(candidate_model, "build_optimizer")
                 else torch.optim.AdamW(model.parameters(), lr=config["learning_rate"]))
    scheduler = (candidate_model.build_scheduler(optimizer, config)
                 if hasattr(candidate_model, "build_scheduler") else None)
    weight = torch.full((2, 1, 1), config["pos_weight"], device=device)
    criterion = (candidate_model.build_loss(config, device) if hasattr(candidate_model, "build_loss")
                 else nn.BCEWithLogitsLoss(pos_weight=weight))
    started = time.monotonic()
    checkpoint_path = args.run_dir / "checkpoint.pt"
    losses = []
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["config"] != config:
            raise ValueError("checkpoint configuration differs from current candidate")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        losses = checkpoint["losses"]
        print(f"resuming after epoch {len(losses)}", flush=True)
    for epoch in range(len(losses), target_epochs):
        model.train()
        total = 0.0
        for batch in loader:
            images, targets = batch[:2]
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(images)
            cell_logits = output[0] if isinstance(output, tuple) else output
            loss = criterion(cell_logits, targets)
            if config.get("tissue_aux", False):
                if not isinstance(output, tuple) or len(output) != 2:
                    raise ValueError("tissue_aux requires (cell_logits, tissue_logits)")
                tissue_target = batch[2].to(device)
                if (tissue_target != 255).any():
                    loss = loss + config.get("tissue_aux_weight", 1.0) * F.cross_entropy(
                        output[1], tissue_target, ignore_index=255)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
        epoch_loss = total / len(train_ids)
        losses.append(epoch_loss)
        if scheduler is not None:
            scheduler.step()
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save({"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                    "losses": losses}, temporary)
        temporary.replace(checkpoint_path)
        print(f"epoch {epoch + 1}/{target_epochs} loss={epoch_loss:.5f}", flush=True)
    torch.save(model.state_dict(), args.run_dir / "model.pt")
    gt = ground_truth(val_ids)
    candidates = predict(model, val_ids, config, device)
    evaluator = load_challenge_eval()
    by_threshold = {}
    for threshold in sorted(set(config["thresholds"])):
        selected = [p for p in candidates if p["probability"] >= threshold]
        scores, _ = score_predictions(selected, gt, evaluator)
        by_threshold[str(threshold)] = scores
    best_threshold = max(by_threshold, key=lambda t: by_threshold[t]["mF1"])
    selected = [p for p in candidates if p["probability"] >= float(best_threshold)]
    best, samples = score_predictions(selected, gt, evaluator)
    organs = {}
    for organ in sorted({METADATA[sample_id]["organ"] for sample_id in val_ids}):
        group = [samples[i] for i, sample_id in enumerate(val_ids) if METADATA[sample_id]["organ"] == organ]
        organs[organ] = {
            name: evaluator._calc_scores(group, cls, evaluator.DISTANCE_CUTOFF)[2]
            for cls, name in evaluator.CLS_IDX_TO_NAME.items()
        }
    cases = []
    for i, sample_id in enumerate(val_ids):
        cases.append({"id": sample_id, "organ": METADATA[sample_id]["organ"],
                      "BC_f1": evaluator._calc_scores([samples[i]], 1, evaluator.DISTANCE_CUTOFF)[2],
                      "TC_f1": evaluator._calc_scores([samples[i]], 2, evaluator.DISTANCE_CUTOFF)[2],
                      "ground_truth_count": sum(p["name"] == f"image_{i}" for p in gt["points"]),
                      "prediction_count": sum(p["name"] == f"image_{i}" for p in selected)})
    metrics = {"config": config, "pilot": args.pilot, "device": device,
               "epochs_trained": len(losses), "stage": args.stage,
               "torch_version": torch.__version__, "numpy_version": np.__version__,
               "train_images": len(train_ids), "val_images": len(val_ids),
               "parameters": sum(p.numel() for p in model.parameters()),
               "train_seconds": round(time.monotonic() - started, 2),
               "losses": losses, "best_threshold": float(best_threshold),
               "scores": best, "threshold_scores": by_threshold, "organ_f1": organs}
    prefix = "screen_" if args.stage == "screen" else ""
    (args.run_dir / f"{prefix}pred_val.json").write_text(json.dumps({"type": "Multiple points", "points": selected}))
    (args.run_dir / f"{prefix}gt_val.json").write_text(json.dumps(gt))
    (args.run_dir / f"{prefix}val_cases.json").write_text(json.dumps(cases, indent=2))
    temporary = args.run_dir / f"{prefix}metrics.json.tmp"
    temporary.write_text(json.dumps(metrics, indent=2))
    temporary.replace(args.run_dir / f"{prefix}metrics.json")
    print(f"val mF1={best['mF1']:.4f} threshold={best_threshold}", flush=True)


if __name__ == "__main__":
    main()
