"""Deterministic source schedules, checkpoint selection, and optimizer-boundary recovery."""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sanvia.evaluation.evaluator import autocast_context, batch_to_device
from sanvia.evaluation.metrics import compute_task_metrics
from sanvia.models.backbone_factory import build_backbone
from sanvia.stage2.export import export_backbone, load_export, verify_initialization
from sanvia.stage2.runtime import Journal, progress
from sanvia.stage2.source_data import SourceDataset, draws, loader
from sanvia.stage2.source_model import SourceModel, label_mass, masked_loss
from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint
from sanvia.utils.io import load_json, save_json
from sanvia.utils.seed import set_global_seed


def plan_sources(names: list[str], settings: dict, strategy: str, seed: int) -> list:
    """Each tuple specifies source, head-only warm-up, and optional replay."""
    quotas = {s: settings["quotas"].get(s, settings.get("train_updates")) for s in names}
    warm = settings["warmup_updates"]
    require(
        all(type(v) is int and v > 0 for v in quotas.values()) and type(warm) is int and warm >= 0,
        "Source update quotas must be positive",
    )
    rng = np.random.default_rng(seed)
    stages = []
    if strategy == "sequential":
        for i, s in enumerate(names):
            steps = [(s, True, False)] * warm
            for j in range(quotas[s]):
                steps.append((s, False, False))
                if i and int((j + 1) * settings["replay_fraction"]) > int(j * settings["replay_fraction"]):
                    steps.append((str(rng.choice(names[:i])), False, True))
            stages.append((s, steps, names[: i + 1]))
    else:
        require(strategy == "multi-dataset" and not settings["replay_fraction"], "Replay is a sequential-only variant")
        steps = []
        for frozen in (True, False):
            pool = [(s, frozen, False) for s in names for _ in range(warm if frozen else quotas[s])]
            rng.shuffle(pool)
            steps.extend(pool)
        stages.append(("joint", steps, names))
    return stages


@torch.no_grad()
def source_scores(model, datasets: dict, names: list[str], settings: dict, device) -> dict:
    """Equal weight per evaluable CE task within a dataset. Positive-only BCE has recall only."""
    model.eval()
    results = {}
    for s in names:
        ds = datasets[s]
        values = {k: [] for k in ds.tasks}
        for data in loader(ds, settings):
            b = batch_to_device(data, device)
            out = model(b["images"], b["view_mask"], s)
            for k in ds.tasks:
                mask = b[k + "_mask"]
                if mask.any():
                    values[k].append((b[k][mask].cpu(), out[k][mask].float().cpu()))
        metrics = {}
        ranked = []
        for k, t in ds.tasks.items():
            if not values[k]:
                metrics[k] = dict(n=0, score=None)
                continue
            truth, logits = [torch.cat(v) for v in zip(*values[k])]
            if t["loss"] == "ce":
                prob = logits.softmax(-1).numpy()
                m = compute_task_metrics(truth.numpy(), prob.argmax(-1), prob, len(t["classes"]))
                metrics[k] = m
                ranked.append(m["macro_f1"])
            else:
                metrics[k] = dict(positive_recall=float((logits >= 0).float().mean()), known_positive_count=len(truth))
        require(bool(ranked), f"No evaluable multiclass validation task for {s}; review split and registry")
        results[s] = dict(tasks=metrics, score=float(np.mean(ranked)))
    return results


def run_stage(
    model, train, val, weights, settings, device, stage, identity, out, resume, origin, tracker=None, interrupt_after=None
):
    """Save model, optimizer, RNG and per-source draw positions at committed update boundaries."""
    name, steps, seen = stage
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    journal = Journal(folder, identity, stage, settings)
    ckpt = journal.restore(resume)
    if ckpt:
        model.load_state_dict(ckpt["model"])
    pos = ckpt["step"] if ckpt else 0
    counts = Counter(ckpt["draws"] if ckpt else {})
    history = ckpt["history"] if ckpt else []
    best_score = ckpt["best_score"] if ckpt else -math.inf
    best_step = ckpt["best_step"] if ckpt else 0
    active_phase = None
    amp = bool(settings["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    cpu_weights = {s: {k: w.cpu() for k, w in table.items()} for s, table in weights.items()}
    windows = settings["accumulation"]
    per_update = settings["batch_size"] * windows
    sources = list(train)
    indices = Counter(s for s, _, _ in steps[pos:])
    streams = {}
    for s, n in indices.items():
        seed = identity["seed"] + 1009 * sources.index(s)
        stream = draws(len(train[s]), counts[s], per_update * n, seed)
        streams[s] = iter(loader(train[s], settings, stream, seed))
    if ckpt:
        restore_rng_state(ckpt["rng"])
    started = time.perf_counter()
    for step in range(pos, len(steps)):
        s, frozen, replay = steps[step]
        if active_phase != frozen:
            active_phase = frozen
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.heads.parameters(), "lr": settings["frozen_head_lr"] if frozen else settings["head_lr"]},
                    {"params": model.backbone.parameters(), "lr": settings["backbone_lr"]},
                ],
                weight_decay=settings["weight_decay"],
            )
            duration = sum(f == frozen for _, f, _ in steps)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=duration)
            if ckpt and ckpt["frozen"] == frozen and step == pos:
                optimizer.load_state_dict(ckpt["optimizer"])
                scheduler.load_state_dict(ckpt["scheduler"])
                scaler.load_state_dict(ckpt["scaler"])
        ckpt = None
        model.set_phase(frozen)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        ids = []
        task_losses = Counter()
        task_counts = Counter()
        effective = 0
        views = 0
        total_loss = 0.0
        window = [next(streams[s]) for _ in range(windows)]
        mass = label_mass(window, train[s].tasks, cpu_weights[s])
        for microbatch in window:
            if not any(microbatch[k + "_mask"].any() for k in train[s].tasks):
                continue
            b = batch_to_device(microbatch, device)
            ids.extend(b["sample_id"])
            views += int(b["view_mask"].sum())
            with autocast_context(device, amp):
                outputs = model(b["images"], b["view_mask"], s)
                loss, parts = masked_loss(outputs, b, train[s].tasks, weights[s], mass)
            if loss is None:
                continue
            for k, v in parts.items():
                task_losses[k] += v
                task_counts[k] += int(b[k + "_mask"].sum())
            total_loss += float(loss.detach())
            scaler.scale(loss).backward()
            effective += 1
        require(math.isfinite(total_loss), "Non-finite source loss")
        require(effective > 0, "No supervised microbatches in a planned optimizer update")
        scaler.unscale_(optimizer)
        if origin and not frozen:
            for k, p in model.backbone.named_parameters():
                if p.grad is not None:
                    p.grad.add_(p.detach() - origin[k], alpha=2 * settings["l2sp"])
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_norm"], error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        counts[s] += len(ids)
        rec = dict(
            step=step + 1,
            source=s,
            frozen=frozen,
            replay=replay,
            loss=total_loss,
            samples=len(ids),
            images=views,
            sample_ids=ids,
            valid_labels=dict(task_counts),
            task_losses=dict(task_losses),
            seconds=time.perf_counter() - start,
        )
        measured = time.perf_counter()
        validation_s = 0.0
        best_save_s = 0.0
        if (step + 1) % settings["eval_every"] == 0 or step + 1 == len(steps):
            scores = source_scores(model, val, seen, settings, device)
            validation_s = time.perf_counter() - measured
            rec["validation"] = {k: v["score"] for k, v in scores.items()}
            score = rec["validation"][name] if name != "joint" else float(np.mean(list(rec["validation"].values())))
            require(all(math.isfinite(v) for v in rec["validation"].values()), "Non-finite source validation")
            if score > best_score:
                best_score, best_step = score, step + 1
                best_start = time.perf_counter()
                save_checkpoint(
                    folder / f"best-{best_step}.pt",
                    dict(identity=identity, model=model.state_dict(), validation=scores, step=best_step),
                )
                best_save_s = time.perf_counter() - best_start
        rec["best_save_s"] = best_save_s
        rec["validation_s"] = validation_s
        rec["peak_gpu_mb"] = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
        history.append(rec)
        if tracker:
            tracker.log_metrics({f"{name}.source_loss": rec["loss"]}, step + 1)
        if step + 1 in journal.slots:
            write_start = time.perf_counter()
            size = journal.commit(
                dict(
                    identity=identity,
                    stage=name,
                    step=step + 1,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    scaler=scaler.state_dict(),
                    rng=capture_rng_state(),
                    draws=dict(counts),
                    best_score=best_score,
                    best_step=best_step,
                    frozen=frozen,
                    history=history,
                    final_validation=scores if step + 1 == len(steps) else None,
                    mlflow_run_id=tracker.run_id if tracker else None,
                    accumulation_pending=0,
                )
            )
            saved = time.perf_counter() - write_start + best_save_s
            save_json(dict(step=step + 1, checkpoint_s=saved, bytes=size), folder / f"save-{step + 1:04d}.json")
            progress(name, step + 1, len(steps), time.perf_counter() - started, step + 1 - pos, device, validation_s, saved)
        if interrupt_after == (name, step + 1):
            raise InterruptedError("Injected optimizer-boundary interruption")
    chosen = folder / f"best-{best_step}.pt"
    journal.check_best(best_step)
    selected = load_checkpoint(chosen)
    require(selected["identity"] == identity and selected["step"] == best_step, "Invalid source-stage best checkpoint")
    # A frozen warm-up can win the validation metric. Keep that state for diagnostics only.
    save_json(selected["validation"], folder / "best_validation.json")
    save_json(dict(file=chosen.name, sha256=journal.best["sha256"], step=best_step), folder / "best.json")
    del selected
    # Restore the authenticated last optimizer boundary on completion and re-entry.
    final = journal.restore(resume=True)
    require(
        final
        and final["step"] == len(steps)
        and not final["frozen"]
        and final.get("final_validation")
        and set(final["final_validation"]) == set(seen)
        and all(torch.isfinite(v).all().item() for v in final["model"].values() if v.is_floating_point()),
        "Missing, frozen or non-finite source stage endpoint",
    )
    model.load_state_dict(final["model"], strict=True)
    pointer = load_json(journal.pointer)
    save_json(
        dict(selected_by="stage_end", step=final["step"], file=pointer["file"], sha256=pointer["sha256"]),
        folder / "transfer.json",
    )
    return history, final["final_validation"]


def train_source(
    spec,
    snapshot,
    data,
    cfg,
    settings,
    strategy,
    seed,
    out: Path,
    identity: dict,
    resume: bool,
    device,
    tracker=None,
    interrupt_after=None,
):
    """Run a complete strategy for one backbone, starting from the Stage 1 weight enum."""
    set_global_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    registry = {s: d["tasks"] for s, d in data.items()}
    backbone = build_backbone(spec, pretrained=cfg["pretrained"])
    origin_record = verify_initialization(backbone, identity, out.parents[1]) if cfg["pretrained"] else None
    if identity.get("imagenet"):
        require(origin_record == identity["imagenet"], "Clean ImageNet tensor digest mismatch")
    model = SourceModel(backbone, registry).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    pre = snapshot.config["data"]["preprocessing"]
    cache = Path(cfg["cache"]) if cfg["cache"] else None

    def datasets(split):
        return {
            s: SourceDataset(
                d, Path(cfg["sources"][s]["root"]), split, spec.input_size, pre, snapshot.config["data"]["augmentation"], cache
            )
            for s, d in data.items()
        }

    train, val = datasets("train"), datasets("validation")
    weights = {s: ds.weights(device) for s, ds in train.items()}
    origin = {k: p.detach().clone() for k, p in model.backbone.named_parameters()} if settings["l2sp"] else {}
    stages = plan_sources(list(data), settings, strategy, seed)
    budget = []
    for stage, steps, _ in stages:
        offsets = Counter()
        expected_views = Counter()
        effective = settings["batch_size"] * settings["accumulation"]
        for source, warmup, replaying in steps:
            seq = draws(len(train[source]), offsets[source], effective, seed + 1009 * list(data).index(source))
            expected_views[source, warmup, replaying] += sum(
                sum(v is not None for v in train[source].rows[i]["views"]) for i, _ in seq
            )
            offsets[source] += effective
        for (s, warm, replay), n in Counter(steps).items():
            samples = n * settings["batch_size"] * settings["accumulation"]
            budget.append(
                dict(
                    stage=stage,
                    source=s,
                    warmup=warm,
                    replay=replay,
                    planned_updates=n,
                    planned_samples=samples,
                    planned_images=expected_views[s, warm, replay],
                    available_train=len(train[s]),
                    expected_passes=samples / len(train[s]),
                )
            )
    pd.DataFrame(budget).to_csv(out / "budget.csv", index=False)
    history = []
    matrix = {}
    started = time.perf_counter()
    for stage in stages:
        rows, scores = run_stage(
            model, train, val, weights, settings, device, stage, identity, out, resume, origin, tracker, interrupt_after
        )
        history.extend(dict(r, stage=stage[0]) for r in rows)
        matrix[stage[0]] = {s: m["score"] for s, m in scores.items()}
        save_json(scores, out / stage[0] / "final_validation.json")
    writes = [load_json(p) for folder, _, _ in stages for p in sorted((out / folder).glob("save-*.json"))]
    save_json(
        dict(
            elapsed_this_session_s=time.perf_counter() - started,
            updates=len(history),
            checkpoint_count=len(writes),
            checkpoint_bytes=sum(w["bytes"] for w in writes),
            checkpoint_s=sum(w["checkpoint_s"] for w in writes),
            validation_s=sum(h["validation_s"] for h in history),
            update_s=sum(h["seconds"] for h in history),
            peak_gpu_mb=max(h["peak_gpu_mb"] for h in history),
        ),
        out / "source_timings.json",
    )
    save_json(history, out / "source_history.json")
    df = pd.DataFrame(history)
    df.drop(columns=["sample_ids"]).to_csv(out / "source_history.csv", index=False)
    exposure = {}
    for s, g in df.groupby("source"):
        ids = sum(g.sample_ids.tolist(), [])
        exposure[s] = dict(
            updates=len(g),
            samples=len(ids),
            images=int(g.images.sum()),
            unique_samples=len(set(ids)),
            repeats=len(ids) - len(set(ids)),
            fraction=len(g) / len(df),
        )
    if cfg["mode"] == "full":
        require(
            len(history) == 216
            and sum(r["frozen"] for r in history) == 24
            and all(r["samples"] == 16 for r in history)
            and all(
                exposure[s]["updates"] == settings["warmup_updates"] + settings["quotas"][s]
                and exposure[s]["images"] == sum(r["planned_images"] for r in budget if r["source"] == s)
                for s in data
            ),
            "Realized source exposure differs from the approved FULL schedule",
        )
    save_json(exposure, out / "actual_budget.json")
    scores = pd.DataFrame.from_dict(matrix, orient="index")
    scores.to_csv(out / "forgetting_matrix.csv")
    save_json((scores.max() - scores.iloc[-1]).to_dict(), out / "forgetting.json")
    fig, ax = plt.subplots()
    plot = ax.imshow(scores.to_numpy(), vmin=0, vmax=1, aspect="auto")
    fig.colorbar(plot, ax=ax)
    ax.set_xticks(range(len(scores.columns)), scores.columns)
    ax.set_yticks(range(len(scores.index)), scores.index)
    fig.tight_layout()
    fig.savefig(out / "forgetting.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    axes[0].plot(df.loss)
    axes[0].set_title("Source loss")
    pd.DataFrame([r.get("validation", {}) for r in history]).plot(ax=axes[1], style="o")
    axes[1].set_title("Validation macro F1")
    axes[2].bar(list(exposure), [r["fraction"] for r in exposure.values()])
    axes[2].set_title("Update fraction")
    fig.tight_layout()
    fig.savefig(out / "source_training.png")
    plt.close(fig)
    path = out / "source_adapted_backbone.pt"
    meta = export_backbone(
        model.backbone,
        spec,
        path,
        dict(
            identity=identity,
            origin="external_supervised",
            imagenet=origin_record,
            tasks=registry,
            preprocessing=pre,
            budget=budget,
            selected_by="stage_end",
            transfer_stages={name: load_json(out / name / "transfer.json") for name, _, _ in stages},
            peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0,
        ),
    )
    load_export(path, spec)
    save_json(dict(backbone_sha256=meta["sha256"], identity=identity), out / "completed.json")
    return path
