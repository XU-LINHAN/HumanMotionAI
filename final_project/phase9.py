"""Paired class-imbalance experiments on the locked December training and validation sets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .dataset import CLASSES, LENGTH, STRIDE, prepare_windows
from .train import device_for, metrics, network, predict
from .portable import require, load_rows, read_pose

ARCHIVE = Path("final_project/runs/formal_20261213")
MANIFEST = "c126c85fad482881dbd939e52d798175b04c36423fb646862c92f8ddc13be0b0"
SEEDS = (42, 43, 44, 45, 46)
KINDS = ("baseline", "enhanced")
METHODS = ("control", "weighted_ce", "balanced_sampling")
EPOCHS = 30
BATCH = 16


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_archive():
    rows = load_rows(("train", "validation"), check_files=True)
    for r in rows:
        read_pose(r)
    return len(rows)


def dump(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def table(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_inputs():
    rows = load_rows(("train", "validation"), check_files=True)
    windows, lengths = {}, []
    for r in rows:
        clip = r["video_id"]
        capture = read_pose(r)
        w = prepare_windows(capture, r)
        require(w["starts"].tolist() == r["relative_starts"], f"Window drift: {clip}")
        windows[clip] = w
        a, b = r["start_frame"], r["end_frame_exclusive"]
        fps = float(capture["fps"])
        coverage = len(np.unique(w["starts"][:, None] + np.arange(LENGTH)))
        lengths.append(dict(clip=clip, split=r["split"], action=r["action"], fps=fps,
                            input_frames=w["frames"], input_seconds=w["frames"]/fps,
                            reviewed_frames=b-a, reviewed_seconds=(b-a)/fps,
                            windows=len(w["starts"]), covered_frames=coverage,
                            uncovered_frames=b-a-coverage))
    return rows, windows, lengths


def training_data(rows, windows, kind):
    train = [r for r in rows if r["split"] == "train"]
    parts = [windows[r["video_id"]][kind] for r in train]
    x = torch.from_numpy(np.concatenate(parts))
    y = torch.tensor([CLASSES.index(r["action"]) for r, part in zip(train, parts) for _ in part])
    mean, scale = x.mean(0), x.std(0, unbiased=False)
    scale[scale < 1e-6] = 1.
    return TensorDataset((x-mean)/scale, y), mean, scale


def weights(y):
    counts = torch.bincount(y, minlength=len(CLASSES))
    require(len(counts) == len(CLASSES) and bool((counts > 0).all()), "Missing training class")
    return len(y) / (len(CLASSES) * counts.float())


def experiment_arm(data, method, seed, device):
    require(method in METHODS, "Unknown training strategy")
    y = data.tensors[1]
    inverse = weights(y)
    sampler = None
    if method == "balanced_sampling":
        sampler = WeightedRandomSampler(inverse[y], len(y), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(data, batch_size=BATCH, shuffle=sampler is None, sampler=sampler,
                        generator=torch.Generator().manual_seed(seed))
    criterion = nn.CrossEntropyLoss(weight=inverse.to(device) if method == "weighted_ce" else None)
    return loader, criterion


def run_trial(kind, method, seed, inputs, validation, windows, out, device):
    data, mean, scale = inputs
    torch.manual_seed(seed)
    loader, criterion = experiment_arm(data, method, seed, device)
    model = network(kind, data.tensors[0].shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    mu, sd = mean.to(device), scale.to(device)
    identity = dict(kind=kind, method=method, seed=seed)
    path = out / "checkpoints" / kind / method / f"seed_{seed}.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    best = (-1., -1.)
    history = []
    for epoch in range(1, EPOCHS+1):
        model.train()
        exposure = torch.zeros(len(CLASSES), dtype=torch.long)
        numerator = denominator = 0.
        for batch, target in loader:
            exposure += torch.bincount(target, minlength=len(CLASSES))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
            mass = len(target) if criterion.weight is None else criterion.weight[target.to(device)].sum().item()
            numerator += loss.item() * mass
            denominator += mass
        records = predict(model, validation, windows, kind, mu, sd, device)
        val = metrics(records)
        score = (val["accuracy"], val["macro_f1"])
        history.append(dict(**identity, epoch=epoch, loss=numerator/denominator,
                            validation_accuracy=score[0], validation_macro_f1=score[1],
                            **dict(zip(CLASSES, exposure.tolist()))))
        if score > best:
            best = score
            torch.save(dict(**identity, epoch=epoch, model=model.state_dict(), mean=mean, scale=scale,
                            classes=list(CLASSES), smoke=False, source_manifest=MANIFEST), path)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    replay = network(kind, data.tensors[0].shape[1])
    replay.load_state_dict(saved["model"])
    records = predict(replay, validation, windows, kind, saved["mean"], saved["scale"], torch.device("cpu"))
    val = metrics(records)
    require((val["accuracy"], val["macro_f1"]) == best, "Checkpoint replay differs")
    return (dict(**identity, epoch=saved["epoch"], validation=val, checkpoint=str(path.relative_to(out).as_posix()),
                 sha256=sha(path)), history, [dict(**identity, **r) for r in records])


def summarize(trials):
    rows = []
    for kind in KINDS:
        for method in METHODS:
            selected = [t for t in trials if t["kind"] == kind and t["method"] == method]
            require([t["seed"] for t in selected] == list(SEEDS), "Unpaired seeds")
            row = dict(kind=kind, method=method)
            for key in ("macro_f1", "accuracy"):
                values = [t["validation"][key] for t in selected]
                row[key] = float(np.mean(values))
                row[key+"_sd"] = float(np.std(values, ddof=1))
            for action in CLASSES:
                row[action+"_recall"] = float(np.mean([t["validation"]["class_recall"][action]
                                                       for t in selected]))
            rows.append(row)
    return rows


def choose(rows):
    return max(rows, key=lambda r: (round(r["macro_f1"], 12), round(r["accuracy"], 12),
                                    -METHODS.index(r["method"]), -KINDS.index(r["kind"])))


def run(out, device):
    require(not out.resolve().is_relative_to(ARCHIVE.resolve()), "Preserve original run")
    count = check_archive()
    out.mkdir(parents=True, exist_ok=False)
    rows, windows, lengths = load_inputs()
    validation = [r for r in rows if r["split"] == "validation"]
    val_windows = {r["video_id"]: windows[r["video_id"]] for r in validation}
    inputs = {kind: training_data(rows, windows, kind) for kind in KINDS}
    y = inputs["baseline"][0].tensors[1]
    require(torch.equal(y, inputs["enhanced"][0].tensors[1]), "Unpaired labels")
    protocol = dict(reference_archive_sha256=MANIFEST, pose_digests_verified=count, classes=CLASSES, seeds=SEEDS,
                    models=KINDS, methods=METHODS, window=LENGTH, stride=STRIDE, epochs=EPOCHS,
                    batch=BATCH, learning_rate=.001, optimizer="Adam", device=str(device),
                    gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                    torch=str(torch.__version__), training_counts=torch.bincount(y).tolist(),
                    training_weights=weights(y).tolist(), draws_per_epoch=len(y),
                    sampling="Inverse frequency per window, replacement only in balanced_sampling",
                    epoch_selection="Validation accuracy, then macro F1, then earliest",
                    method_selection="Mean validation macro F1, then mean accuracy, then protocol method and model order",
                    primary_checkpoint_seed=SEEDS[0], test_evaluated=False)
    dump(out/"protocol.json", protocol)
    table(out/"lengths.csv", lengths)
    trials, history, predictions = [], [], []
    for kind in KINDS:
        for seed in SEEDS:
            for method in METHODS:
                t, h, p = run_trial(kind, method, seed, inputs[kind], validation, val_windows, out, device)
                trials.append(t)
                history.extend(h)
                predictions.extend(p)
                print(kind, method, seed, t["epoch"], t["validation"]["macro_f1"], flush=True)
    summary = summarize(trials)
    winner = choose(summary)
    selection = dict(overall=winner, by_architecture={k: choose([s for s in summary if s["kind"] == k])
                                                     for k in KINDS})
    selection["representative"] = next(t for t in trials if t["seed"] == SEEDS[0] and
                                       all(t[k] == winner[k] for k in ("kind", "method")))
    require(check_archive() == count, "Archive changed during run")
    dump(out/"trials.json", trials)
    dump(out/"selection.json", selection)
    table(out/"history.csv", history)
    table(out/"validation_predictions.csv", predictions)
    table(out/"summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    run(args.output, device_for(args.device))
