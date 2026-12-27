"""One shared source loop for sequential, joint, selective and multi-view fits."""

import hashlib
from collections import Counter
from time import perf_counter as clock

import torch
from torch import nn

from sanvia.evaluation.evaluator import batch_to_device
from sanvia.evaluation.metrics import compute_task_metrics
from sanvia.models.backbone_factory import build_backbone
from sanvia.stage2.export import export_backbone, verify_initialization
from sanvia.stage2.source_data import draws, loader
from sanvia.stage2.source_model import SourceModel, label_mass, masked_loss
from sanvia.stage2.stage1_artifacts import require
from sanvia.training.checkpointing import capture_rng_state, restore_rng_state
from sanvia.training.scheduler import build_warmup_cosine
from sanvia.utils.io import save_json
from sanvia.utils.seed import set_global_seed

from .config import NAMES, schedule
from .contrastive import PairingBlocked, Queue, pairs, projection
from .precision import make_scaler, protect_attention, update
from .trainability import activate, inventory


def distribution(train, weights):
    summaries = {}
    for name, ds in train.items():
        for task, t in ds.tasks.items():
            values = [v for r in ds.rows for v in r["tasks"][task]]
            classes = t["classes"]
            if t["loss"] == "ce":
                counts = Counter(v["y"] for v in values if v["mask"])
                w = weights[name][task]
                require(
                    len(w) == len(classes) and torch.isfinite(w).all() and (w >= 0).all() and w.sum() > 0, "Invalid class weights"
                )
                masses = w.tolist()
            else:
                counts = Counter(j for v in values for j, m in enumerate(v["mask"]) if m)
                masses = [1] * len(classes)
            result = {c: dict(count=counts[i], weight=masses[i]) for i, c in enumerate(classes)}
            print(name, task, result)
            absent = [c for c in classes if not result[c]["count"]]
            if absent:
                print(
                    "No valid training labels after reviewed mapping and masking",
                    name,
                    task,
                    absent,
                    "Excluded or unannotated classes cannot supply negatives. Inspect effective_coverage.csv.",
                )
            if task == "pathology":
                require(all(counts[i] for i in range(len(classes))), "Mandatory pathology class missing")
            summaries[name + "/" + task] = result
    return summaries


@torch.inference_mode()
def validate(model, val, names, weights, settings, device, amp=False):
    model.eval()
    result = {}
    for name in names:
        tasks = val[name].tasks
        acc = {k: [] for k in tasks}
        for raw in loader(val[name], dict(settings, workers=0)):
            b = batch_to_device(raw, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(b["images"], b["view_mask"], name)
            for k, p in out.items():
                mask = b[k + "_mask"]
                acc[k].append((p[mask].float(), b[k][mask]))
        scores, losses, diagnostics = {}, {}, {}
        for k, t in tasks.items():
            p, y = [torch.cat(v) for v in zip(*acc[k])]
            require(torch.isfinite(p).all(), "Invalid validation logits")
            if not len(y):
                continue
            if t["loss"] == "ce":
                w = weights[name][k]
                if w[y.long()].sum() > 0:
                    losses[k] = float(nn.functional.cross_entropy(p, y.long(), weight=w))
                prob = p.softmax(-1).cpu().numpy()
                scores[k] = compute_task_metrics(y.cpu().numpy(), prob.argmax(1), prob, len(t["classes"]))["macro_f1"]
            else:
                require((y == 1).all(), "Unexpected negative in positive-only task")
                diagnostics[k] = dict(positive_recall=float((p >= 0).float().mean()), known_positives=len(y))
                losses[k] = float(nn.functional.binary_cross_entropy_with_logits(p, y.float()))
        require(scores and losses, "No evaluable source validation task")
        result[name] = dict(
            score=sum(scores.values()) / len(scores),
            tasks=scores,
            positive_only=diagnostics,
            loss=sum(losses.values()) / len(losses),
        )
    return result


def optimize(model, step, s):
    # AdamW skips parameters with grad=None. Phase 3 retains phase 2 moments.
    heads = list(model.heads.parameters()) + list(getattr(model, "projection", nn.Identity()).parameters())
    opt = torch.optim.AdamW(
        [
            dict(params=heads, lr=s["frozen_head_lr"] if step["phase"] == "head" else s["head_lr"]),
            dict(params=model.backbone.parameters(), lr=s["backbone_lr"]),
        ],
        weight_decay=s["weight_decay"],
    )
    return opt, build_warmup_cosine(opt, step["duration"], 0, s["min_ratio"])


def fit_source(run, spec, train, val, device, settings, interrupt=None):
    identity = run.identity
    arm = identity["strategy"]
    amp = identity.get("precision", "fp32") == "fp16"
    require(not amp or identity["scope"] == "synthetic" or device.type == "cuda", "FP16 requires CUDA")
    scaler = make_scaler(device, amp)
    folder = run.root / "source"
    path = folder / "encoder.pt"
    if run.complete("source"):
        return path
    s, plan = schedule(arm, identity["scope"] == "pilot")
    set_global_seed(42)
    bb = build_backbone(spec, pretrained=identity["scope"] != "synthetic")
    require(verify_initialization(bb, identity, run.root.parent) == identity["imagenet"], "ImageNet tensor mismatch")
    model = SourceModel(bb, {n: train[n].tasks for n in NAMES})
    pairing = {}
    keys = {}
    if arm == "B3":
        keys, pairing = pairs(train["CMMD"])
        if not any(a.isdisjoint(b) for a in keys.values() for b in keys.values()):
            raise PairingBlocked(f"CMMD needs two independent verified training CC/MLO pairs. {pairing}")
        with torch.random.fork_rng(devices=[]):
            model.projection = projection(bb.feature_dim)
    protect_attention(model, amp)
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    weights = {n: d.weights(device) for n, d in train.items()}
    classes = distribution(train, weights)
    cpu = {n: {k: w.cpu() for k, w in ws.items()} for n, ws in weights.items()}
    restored = run.restore("source")
    start = 0 if not restored else restored["step"]
    state = restored["state"] if restored else {}
    history = state.get("history", [])
    best = state.get("best", {})
    phases = state.get("phases", {})
    counts = Counter(r["source"] for r in history)
    # Hash only for recovery checks. Draw identities stay in private states.
    sampling = state.get("sampling", {})
    seen = {n: set(v) for n, v in state.get("seen", {}).items()} or {n: set() for n in NAMES}
    queue = Queue(s["queue"], s["temperature"], state.get("queue"))
    if restored:
        require(
            state["schedule"] == plan and len(history) == start <= len(plan) and counts == state["counts"],
            "Source cursor mismatch",
        )
        model.load_state_dict(state["model"], strict=True)
        require(bool(state["scaler"]) == amp, "Mismatched source scaler")
        if amp:
            scaler.load_state_dict(state["scaler"])
    streams = {}
    for i, n in enumerate(NAMES):
        remaining = sum(p["source"] == n for p in plan[start:])
        if remaining:
            seed = 42 + 1009 * i
            stream = draws(len(train[n]), 16 * counts[n], 16 * remaining, seed)
            streams[n] = iter(loader(train[n], settings, stream, seed))
    if restored:
        restore_rng_state(state["rng"])
    cycle = None
    began = clock()
    for step in plan[start:]:
        n, i, phase, stage = [step[k] for k in ("source", "step", "phase", "stage")]
        if cycle != step["cycle"]:
            cycle = step["cycle"]
            opt, scheduler = optimize(model, step, s)
            if restored and plan[start - 1]["cycle"] == cycle:
                opt.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
            restored = state = None
        if i == start + 1 or plan[i - 2]["phase"] != phase or "validation" in history[-1]:
            activate(model, phase)
        phase_key = stage + "/" + phase
        if phase_key not in phases:
            phases[phase_key] = inventory(model)
        t = clock()
        window = [next(streams[n]) for _ in range(s["accumulation"])]
        wait = clock() - t
        tasks = train[n].tasks
        mass = label_mass(window, tasks, cpu[n])
        ids = [x for b in window for x in b["sample_id"]]
        require(len(ids) == 16, "Incomplete source update")

        def backward(window=window, n=n, phase=phase, tasks=tasks, mass=mass):
            pending, negatives = [], []
            supervised = contrast = aux_time = grad = 0.0
            aux_batches = 0
            for raw in window:
                b = batch_to_device(raw, device)
                indices = [j for j, x in enumerate(raw["sample_id"]) if x in keys] if n == "CMMD" and phase == "full" else []
                features = []
                hook = bb.register_forward_hook(lambda _m, _x, y, dest=features: dest.append(y)) if indices else None
                try:
                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        out = model(b["images"], b["view_mask"], n)
                finally:
                    if hook:
                        hook.remove()
                require(
                    set(out) == set(tasks)
                    and all(y.shape[-1] == len(tasks[k]["classes"]) and torch.isfinite(y).all() for k, y in out.items()),
                    "Invalid logits or head width",
                )
                loss, _ = masked_loss(out, b, tasks, weights[n], mass)
                require(loss is not None and torch.isfinite(loss), "Empty or nonfinite supervision")
                supervised += float(loss.detach())
                if indices:
                    tick = clock()
                    mask = b["view_mask"]
                    # Projection, similarity and auxiliary reduction stay in FP32.
                    f = features[0].float()
                    slots = f.new_zeros((*mask.shape, bb.feature_dim))
                    slots[mask] = f
                    x = slots[indices]
                    aux, item, ns = queue.loss(model.projection, x, [keys[raw["sample_id"][j]] for j in indices])
                    pending.append(item)
                    if aux is not None:
                        negatives.extend(ns)
                        aux_batches += 1
                        term = aux * s["contrastive_weight"] / s["accumulation"]
                        grad += float(torch.autograd.grad(term, x, retain_graph=True)[0].norm())
                        loss = loss + term
                        contrast += float(aux.detach()) / s["accumulation"]
                    aux_time += clock() - tick
                scaler.scale(loss).backward()
            return pending, negatives, supervised, contrast, aux_time, grad, aux_batches

        values, norm, retries = update(model, opt, scaler, s["clip"], backward)
        pending, negatives, supervised, contrast, aux_time, grad, aux_batches = values
        lrs = [g["lr"] for g in opt.param_groups]
        scheduler.step()
        queue.commit(pending)
        counts[n] += 1
        seen[n].update(ids)
        sampling[n] = hashlib.sha256((sampling.get(n, "") + repr(ids)).encode()).hexdigest()
        samples = 16 * counts[n]
        rec = dict(
            step=i,
            stage=stage,
            source=n,
            phase=phase,
            updates=counts[n],
            microbatches=2,
            samples=16,
            presentations=samples,
            microbatches_to_date=2 * counts[n],
            images=sum(int(b["view_mask"].sum()) for b in window),
            unique=len(seen[n]),
            reuse=1 - len(seen[n]) / samples,
            passes=samples / len(train[n]),
            skipped=retries,
            loss_scale=scaler.get_scale(),
            valid={k: sum(int(b[k + "_mask"].sum()) for b in window) for k in tasks},
            percent=phases[phase_key]["percent"],
            head_lr=lrs[0],
            encoder_lr=lrs[1] if phase != "head" else 0.0,
            norm=norm,
            supervised=supervised,
            contrastive=contrast if aux_batches else None,
            loss=supervised + s["contrastive_weight"] * contrast,
            anchors=2 * len(negatives),
            negatives=sum(negatives) / len(negatives) if negatives else None,
            insufficient=sum(len(x) for x, _ in pending) - len(negatives),
            queue=len(queue.keys),
            feature_grad_norm=grad,
            additional_images=0,
            auxiliary_s=aux_time,
            load_s=wait,
            seconds=clock() - t,
            peak_mb=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0,
        )
        history.append(rec)
        endpoint = i == len(plan) or plan[i]["stage"] != stage
        boundary = endpoint or plan[i]["phase"] != phase
        labels = []
        if boundary or i % s["eval_every"] == 0:
            tick = clock()
            v = validate(model, val, step["seen"], weights, settings, device, amp)
            rec.update(validation=v, validation_s=clock() - tick, endpoint=endpoint)
            score = v[stage]["score"] if stage != "joint" else sum(x["score"] for x in v.values()) / len(v)
            if score > best.get(stage, {}).get("score", -1):
                best[stage] = dict(score=score, step=i)
                labels.append("best-" + stage)
            if boundary:
                labels.append("end-" + phase_key)
        if boundary or i % s["checkpoint_every"] == 0 or i % s["eval_every"] == 0:
            times = run.commit(
                "source",
                i,
                dict(
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(),
                    rng=capture_rng_state(),
                    counts=counts,
                    sampling=sampling,
                    phase=phase,
                    scaler=scaler.state_dict() if amp else None,
                    seen=seen,
                    queue=queue.state(),
                    history=history,
                    best=best,
                    phases=phases,
                    schedule=plan,
                ),
                labels,
            )
            run.update(
                "RUNNING",
                source_updates=i,
                dataset=n,
                phase=phase,
                elapsed_s=sum(r["seconds"] + r.get("validation_s", 0) for r in history),
            )
            print(
                f"{spec.name} {arm} {i}/{len(plan)} {n} {counts[n]}/{s['quotas'][n] + s['warmup_updates']} {phase} {rec['percent']:.1f}% loss {rec['loss']:.4f} aux {rec['contrastive']} lr {lrs} grad {norm:.2f} retries {retries} scale {scaler.get_scale()} {16 / rec['seconds']:.1f} samples/s GPU {rec['peak_mb']:.0f} MiB wait {wait:.2f}s val {rec.get('validation', {})} {rec.get('validation_s', 0):.1f}s save {times['local_s']:.1f}s durable {run.record['durable']} ETA {(len(plan) - i) * (clock() - began) / (i - start) / 60:.1f} min",
                flush=True,
            )
        if interrupt == i:
            raise InterruptedError("Synthetic source interruption")
    require(
        counts == Counter(p["source"] for p in plan) and len(history) == len(plan) and all(r["samples"] == 16 for r in history),
        "Exposure mismatch",
    )
    if arm == "B3" and not any(r["anchors"] and r["feature_grad_norm"] > 0 for r in history):
        raise PairingBlocked("No usable CMMD contrastive gradient at budget endpoint")
    final = run.restore("source")
    require(final["step"] == len(plan) and final["state"]["history"][-1]["endpoint"], "Incomplete endpoint")
    model.load_state_dict(final["state"]["model"])
    require(all(torch.isfinite(v).all() for v in model.state_dict().values()), "Nonfinite source weights")
    export_backbone(bb, spec, path, dict(identity=identity, updates=len(plan), selected_by="stage_end"))
    save_json(dict(history=history, best=best, phases=phases, pairing=pairing, classes=classes), folder / "source.json")
    run.seal("source", ["encoder.pt", "encoder_metadata.json", "source.json"])
    run.update("SOURCE_COMPLETE", source_updates=len(plan))
    return path
