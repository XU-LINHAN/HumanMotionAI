"""Train and compare MLPs with video-level evaluation."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import CLASSES


def device_for(request):
    device = "cuda" if request == "auto" and torch.cuda.is_available() else request
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return torch.device("cpu" if device == "auto" else device)


def network(kind, size):
    first, second = (128, 64) if kind == "baseline" else (192, 96)
    layers = [nn.Linear(size, first), nn.ReLU(), nn.Linear(first, second), nn.ReLU()]
    if kind == "enhanced":
        layers.append(nn.Dropout(.2))
    return nn.Sequential(*layers, nn.Linear(second, len(CLASSES)))


def predict(model, rows, windows, kind, mean, scale, device):
    model.eval()
    records = []
    with torch.inference_mode():
        for row in rows:
            clip = row["video_id"]
            values = torch.from_numpy(windows[clip][kind])
            chunks = ((batch.to(device) - mean) / scale for batch in values.split(256))
            vector = torch.cat([model(batch).softmax(1) for batch in chunks]).mean(0).cpu()
            predicted = CLASSES[int(vector.argmax())]
            records.append(dict(video_id=clip, actual=row["action"], predicted=predicted,
                                confidence=float(vector.max()), windows=len(values),
                                incorrect=predicted != row["action"],
                                **{f"p_{c.lower()}": float(p) for c, p in zip(CLASSES, vector)}))
    return records


def metrics(records):
    counts = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for row in records:
        counts[CLASSES.index(row["actual"]), CLASSES.index(row["predicted"])] += 1
    tp = counts.diagonal()
    predicted, actual = counts.sum(0), counts.sum(1)
    precision = np.divide(tp, predicted, out=np.zeros(len(CLASSES)), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros(len(CLASSES)), where=actual > 0)
    size = predicted + actual
    f1 = np.divide(2 * tp, size, out=np.zeros(len(CLASSES)), where=size > 0)
    return dict(accuracy=float(counts.trace()/counts.sum()), macro_f1=float(f1.mean()),
                macro_precision=float(precision.mean()), macro_recall=float(recall.mean()),
                class_precision=dict(zip(CLASSES, precision.tolist())),
                class_recall=dict(zip(CLASSES, recall.tolist())),
                class_f1=dict(zip(CLASSES, f1.tolist())), confusion_matrix=counts.tolist(),
                videos=int(counts.sum()))


def fit(kind, rows, windows, splits, output, epochs, seed, device, smoke):
    torch.manual_seed(seed)
    train_rows = [row for row in rows if splits[row["video_id"]] == "train"]
    validation = [row for row in rows if splits[row["video_id"]] == "validation"]
    test = [row for row in rows if splits[row["video_id"]] == "test"]
    x = torch.from_numpy(np.concatenate([windows[row["video_id"]][kind] for row in train_rows]))
    y = torch.tensor([CLASSES.index(row["action"]) for row in train_rows
                      for _ in windows[row["video_id"]][kind]])
    mean = x.mean(0)
    scale = x.std(0, unbiased=False)
    scale[scale < 1e-6] = 1
    loader = DataLoader(TensorDataset((x-mean)/scale, y), batch_size=16, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = network(kind, x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    criterion = nn.CrossEntropyLoss()
    best_score = (-1, -1)
    mean_device, scale_device = mean.to(device), scale.to(device)
    checkpoint = output / "checkpoints" / kind / "best_mlp.pth"
    checkpoint.parent.mkdir(parents=True)
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        losses = 0.
        for batch, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
            losses += loss.item() * len(batch)
        validation_metrics = metrics(predict(model, validation, windows, kind, mean_device, scale_device, device))
        score = (validation_metrics["accuracy"], validation_metrics["macro_f1"])
        history.append(dict(epoch=epoch, train_loss=losses/len(y),
                            validation_accuracy=score[0], validation_macro_f1=score[1]))
        if score > best_score:
            best_score = score
            torch.save(dict(model=model.state_dict(), mean=mean, scale=scale, kind=kind,
                            epoch=epoch, classes=list(CLASSES), smoke=smoke), checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    records = predict(model, test, windows, kind, mean_device, scale_device, device)
    return dict(best_epoch=saved["epoch"], validation_accuracy=best_score[0],
                validation_macro_f1=best_score[1], test=metrics(records), history=history), records


def make_plots(output, report, smoke):
    suffix = " — SYNTHETIC SMOKE" if smoke else ""
    kinds = ("baseline", "enhanced")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for axis, kind in zip(axes, kinds):
        counts = np.asarray(report[kind]["test"]["confusion_matrix"])
        axis.imshow(counts, cmap="Blues", vmin=0, vmax=max(1, counts.max()))
        for (i, j), value in np.ndenumerate(counts):
            axis.text(j, i, str(value), ha="center", va="center",
                      color="white" if value > counts.max()/2 else "black")
        axis.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES,
                 yticklabels=CLASSES, xlabel="Predicted", ylabel="Actual", title=kind.title())
    fig.suptitle("Held-out video confusion matrices" + suffix)
    fig.savefig(output / "confusion_matrix.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for kind in kinds:
        history = report[kind]["history"]
        for ax, key in zip(axes, ("train_loss", "validation_accuracy")):
            ax.plot([r["epoch"] for r in history], [r[key] for r in history], label=kind.title())
            ax.set(xlabel="Epoch", ylabel=key.replace("_", " ").capitalize())
            ax.legend()
    fig.suptitle("Training and validation" + suffix)
    fig.savefig(output / "training_curves.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for i, key in enumerate(("accuracy", "macro_f1")):
        ax.bar(np.arange(2)+(i-.5)*.35, [report[kind]["test"][key] for kind in kinds],
               width=.35, label=key.replace("_", " ").title())
    ax.set(xticks=range(2), xticklabels=["Baseline", "Enhanced"], ylim=(0, 1),
           title="Held-out video metrics" + suffix)
    ax.legend()
    fig.savefig(output / "accuracy.png", dpi=140)
    plt.close(fig)


def compare(rows, windows, splits, output, epochs, seed, device, smoke=False):
    if epochs < 1:
        raise ValueError("Epoch count must be positive")
    report = dict(run_type="synthetic_smoke" if smoke else "recorded_dataset",
                  classes=CLASSES, device=str(device), seed=seed, epochs=epochs)
    records = []
    for kind in ("baseline", "enhanced"):
        report[kind], predictions = fit(kind, rows, windows, splits, output, epochs, seed, device, smoke)
        records.extend(dict(model=kind, **row) for row in predictions)
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_plots(output, report, smoke)
    return records
