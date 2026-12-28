from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from sanvia.utils.io import save_json

from .dataset import load_array
from .geometry import transform


def draw(ax, box, color="orange"):
    x, y, u, v = box
    ax.add_patch(Rectangle((x, y), u - x, v - y, edgecolor=color, facecolor="none", lw=1.5))


def preview(rows, index, boxes, pre):
    fig, axes = plt.subplots(len(rows) * 2, 3, figsize=(10, 6 * len(rows)), squeeze=False)
    for i, row in enumerate(rows):
        for j, v in enumerate(("cc", "mlo")):
            key = row[v + "_image_id"]
            m = index[key]
            raw = load_array(m["native"])
            x, y, u, b = m["bounds"]
            ax = axes[2 * i + j]
            ax[0].imshow(raw, cmap="gray")
            draw(ax[0], m["bounds"], "cyan")
            ax[1].imshow(raw[y:b, x:u], cmap="gray")
            ax[2].imshow((load_array(m["path"])[0] - pre["imagenet_mean"][0]) / pre["imagenet_std"][0], cmap="gray")
            for box in boxes.get(key, ()):
                draw(ax[0], box)
                draw(ax[1], np.asarray(box) - [x, y, x, y])
                draw(ax[2], transform(box, np.array(m["matrix"])))
            for a, t in zip(ax, [row["laterality"] + " " + v.upper() + " • original", "crop", "normalized • channel 1"]):
                a.set_title(t)
                a.axis("off")
    fig.tight_layout()
    return fig


def reports(root, history, m, pred):
    save_json(m, root / "metrics.json")
    pred.to_csv(root / "predictions.csv", index=False)
    save_json(m.get("localization", {}), root / "localization_metrics.json")
    per = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for t, ax in zip(("birads", "density"), axes):
        labels = list("12345" if t == "birads" else "ABCD")
        per.append(pd.DataFrame(m[t]["per_class"]).assign(task=t, label=labels))
        for k, f in [("confusion_matrix", "confusion_matrix"), ("normalized", "normalized_confusion_matrix")]:
            path = root / (("" if t == "birads" else "density_") + f + ".csv")
            pd.DataFrame(m[t][k], index=labels, columns=labels).to_csv(path)
        ax.imshow(m[t]["normalized"], vmin=0, vmax=1, cmap="Blues")
        for (i, j), n in np.ndenumerate(m[t]["confusion_matrix"]):
            ax.text(j, i, str(n), ha="center", va="center", color="white" if m[t]["normalized"][i][j] > 0.5 else "black")
        ax.set(
            xticks=range(len(labels)),
            yticks=range(len(labels)),
            xticklabels=labels,
            yticklabels=labels,
            title=t,
            xlabel="Predicted",
            ylabel="Reference",
        )
    fig.tight_layout()
    fig.savefig(root / "confusion.png")
    plt.close(fig)
    pd.concat(per).to_csv(root / "per_class_metrics.csv", index=False)
    df = pd.DataFrame(history).set_index("epoch")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df[["train_total", "val_total"]].plot(ax=axes[0], title="Loss")
    df[["birads", "density", "overall"]].plot(ax=axes[1], title="Validation Macro F1")
    fig.tight_layout()
    fig.savefig(root / "training_curves.png")
    plt.close(fig)


def attention_plot(ds, model, device):
    import torch

    from .dataset import collate
    from .engine import move, predict

    i = next((i for i, r in enumerate(ds.rows) if any(r[v + "_image_id"] in ds.boxes for v in ("cc", "mlo"))), 0)
    b = collate([ds[i]])
    with torch.no_grad():
        out = predict(model, move(b, device))
    fig, axes = plt.subplots(2, 2, figsize=(8, 9))
    for j, ref in enumerate(b["refs"][0]):
        axes[j, 0].imshow(load_array(Path(ref["native"])), cmap="gray")
        for r in out["regions"][j]:
            draw(axes[j, 0], r["box"], "cyan")
        for box in ds.boxes.get(ref["id"], ()):
            draw(axes[j, 0], box)
        axes[j, 1].imshow(out["heat"][0, j].sigmoid().cpu(), cmap="inferno")
        axes[j, 0].set_title(("CC", "MLO")[j] + " • predicted patch in cyan")
        axes[j, 1].set_title("Predicted attention")
    return fig
