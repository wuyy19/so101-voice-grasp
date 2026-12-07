"""Offline, target-conditioned SmolVLA training on SO-101 trajectories."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from collections import Counter
from functools import lru_cache
from unittest.mock import patch

os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
)
import numpy as np
import torch
from transformers import AutoTokenizer
from safetensors.numpy import load_file, save_file
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from counterfactual import make_counterfactual, evaluate_predictions

ROOT: Path
DATA: Path
CACHE: Path
BASE: Path
VLM: str
TASK = "Pick up the outlined object and hold it for three seconds."
CAM = [f"observation.images.camera{i}" for i in (1, 2, 3)]
H = 50
SEED = 617081


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temp.replace(path)


def stable_number(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def bbox_values(box):
    from so101_grasp.conditioning import state_with_box

    return state_with_box(np.zeros(6, np.float32), box, (640, 480))[6:]


def domain_of(path):
    directory = path.relative_to(DATA).parts[0]
    return directory if directory in ("local", "tools", "bowl") else "cube"


def model_load(path):
    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(str(path), local_files_only=True)
    cfg.vlm_model_name = VLM
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA device with bfloat16 support.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    p = (
        SmolVLAPolicy.from_pretrained(str(path), config=cfg, local_files_only=True)
        .to("cuda")
        .eval()
    )
    p.config.resize_imgs_with_padding = (384, 384)
    p.config.input_features["observation.state"].shape = (10,)
    p.config.num_steps = 10
    return p


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


@torch.inference_mode()
def encode(p, arr):
    features = []
    for i in range(0, len(arr), 8):
        x = (
            torch.from_numpy(np.ascontiguousarray(arr[i : i + 8]))
            .to("cuda")
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
        )
        with amp():
            pixels = p.prepare_images({CAM[0]: x})[0][0]
            v = p.model.vlm_with_expert.embed_image(pixels)
        features.append(v.half().cpu().numpy())
    return np.concatenate(features)


def prep_one(p, path):
    with path.with_suffix(".json").open(encoding="utf-8-sig") as f:
        meta = json.load(f)
    domain = domain_of(path)
    dest = CACHE / domain / path.stem
    if (dest / "metadata.json").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(path, allow_pickle=False) as d:
        state, action = d["state"], d["action"]
        if (
            state.shape != action.shape
            or state.shape[1:] != (6,)
            or not np.isfinite([state, action]).all()
        ):
            raise ValueError(f"Invalid vectors: {path}")
        box = meta["bbox_xyxy"]
        wrong = None
        clean = d["front0"] if "front0" in d else None
        if clean is not None and meta.get("distractor_boxes"):
            wrong = make_counterfactual(
                clean,
                box,
                target_color=meta.get("target_color", meta.get("target")),
                other_boxes=meta["distractor_boxes"],
                coord_size=(640, 480),
            )
        candidate = np.unique(
            np.linspace(0, len(state) - 2, min(36, len(state) - 1)).round().astype(int)
        )
        images = [encode(p, d[key][candidate]) for key in ("front", "wrist")]
        refs = [d["ref"]]
        if wrong is not None:
            refs += [wrong["correct_image"], wrong["image"]]
        refemb = encode(p, np.stack(refs))
        np.save(dest / "images.npy", np.stack(images, axis=1))
        np.savez(
            dest / "small.npz", state=state, action=action, idx=candidate, ref=refemb
        )
    write_json(
        dest / "metadata.json",
        dict(
            source=domain,
            split=meta["split"],
            episode=path.stem,
            target=meta.get("target_color", meta.get("target")),
            bbox=box,
            other=None if wrong is None else wrong["bbox_xyxy"],
            raw=path.relative_to(DATA).as_posix(),
        ),
    )


def prepare_loop(p, watch, domains):
    CACHE.mkdir(exist_ok=True)
    encoder = p.model.vlm_with_expert.get_vlm_model()
    if any(
        t.requires_grad
        for m in (encoder.connector, encoder.vision_model)
        for t in m.parameters()
    ):
        raise RuntimeError("Only frozen image features may be cached")
    count = 0
    while True:
        files = [
            f
            for f in DATA.rglob("*.npz")
            if domain_of(f) in domains and f.with_suffix(".json").is_file()
        ]
        new = [
            f
            for f in files
            if not (CACHE / domain_of(f) / f.stem / "metadata.json").exists()
        ]
        for f in sorted(new):
            prep_one(p, f)
            count += 1
            if count % 20 == 0:
                print("cache", count, f.stem, flush=True)
        if not watch or (
            not new
            and all(
                (DATA / f"{'public' if d == 'cube' else d}_complete.json").is_file()
                for d in domains
            )
        ):
            return
        time.sleep(2)


class Episode:
    def __init__(self, folder):
        self.dir = folder
        self.info = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        self.source, self.split, self.name = (
            self.info[k] for k in ("source", "split", "episode")
        )
        with np.load(folder / "small.npz") as d:
            self.state, self.action, self.idx, self.refs = (
                d[k] for k in ("state", "action", "idx", "ref")
            )
        self.box = bbox_values(self.info["bbox"])
        self.other = (
            bbox_values(self.info["other"]) if self.info["other"] is not None else None
        )


@lru_cache(maxsize=48)
def mapped(folder):
    return np.load(folder / "images.npy", mmap_mode="r")


def get_stats(episodes):
    stats = {}
    for domain in sorted(set(e.source for e in episodes)):
        rows = [e for e in episodes if e.source == domain and e.split == "train"]
        stats[domain] = {}
        for key in ("state", "action"):
            v = np.concatenate([getattr(e, key) for e in rows])
            stats[domain][key] = [v.mean(axis=0), v.std(axis=0).clip(min=2.0)]
    return stats


@contextmanager
def cached_mode(p):
    def passthrough(batch):
        images = [batch[k] for k in CAM]
        masks = [
            torch.ones(len(images[0]), device=images[0].device, dtype=torch.bool)
        ] * 3
        return images, masks

    with (
        patch.object(p, "prepare_images", passthrough),
        patch.object(p.model.vlm_with_expert, "embed_image", lambda x: x),
    ):
        yield


def as_cuda(x):
    return torch.from_numpy(np.ascontiguousarray(x)).to("cuda")


class Batches:
    def __init__(self, stats, orient_tool_cue=False):
        self.stats = stats
        self.orient_tool_cue = orient_tool_cue
        tok = AutoTokenizer.from_pretrained(VLM, local_files_only=True)(
            TASK + "\n",
            max_length=48,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.tokens, self.mask = (
            tok.input_ids.to("cuda"),
            tok.attention_mask.to("cuda").bool(),
        )

    def make(self, items):
        cams = [[], [], []]
        state, act, mask = [], [], []
        for e, j, kind in items:
            t = int(e.idx[j])
            images = mapped(e.dir)[j]
            for k in (0, 1):
                cams[k].append(images[k])
            cams[2].append(e.refs[kind])
            sm, ss = self.stats[e.source]["state"]
            am, ast = self.stats[e.source]["action"]
            coord = e.other if kind == 2 else e.box
            if self.orient_tool_cue and e.source == "tools":
                # This dataset's camera sees the opposite horizontal base-pan direction.
                # Only its numeric cue changes. The visual outline stays on the actual object.
                coord = coord.copy()
                coord[0] = 1 - coord[0]
            state.append(
                np.r_[
                    (e.state[t] - sm) / ss,
                    (coord - np.array([0.5, 0.5, 0.15, 0.15], np.float32))
                    / np.array([0.25, 0.25, 0.12, 0.12], np.float32),
                ]
            )
            ts = np.arange(t, t + H)
            valid = ts < len(e.action)
            act.append((e.action[ts.clip(max=len(e.action) - 1)] - am) / ast)
            mask.append(~valid)
        b = {c: as_cuda(np.stack(xs)).bfloat16() for c, xs in zip(CAM, cams)}
        b.update(
            {
                "observation.state": as_cuda(np.stack(state)).float(),
                "action": as_cuda(np.stack(act)).float(),
                "action_is_pad": as_cuda(np.stack(mask)),
                OBS_LANGUAGE_TOKENS: self.tokens.expand(len(items), -1),
                OBS_LANGUAGE_ATTENTION_MASK: self.mask.expand(len(items), -1),
            }
        )
        return b


def evaluation_items(rows, split, limit):
    selected = []
    for domain in sorted(set(e.source for e in rows)):
        r = sorted(
            (e for e in rows if e.source == domain and e.split == split),
            key=lambda e: stable_number(e.name),
        )
        if domain != "local":
            pools = {
                k: [e for e in r if e.info["target"] == k]
                for k in sorted(set(e.info["target"] for e in r))
            }
            r = [e for pool in pools.values() for e in pool[:limit]]
        for e in r:
            for f in [0, 0.2, 0.55] if domain != "local" else [0, 0.25, 0.6, 0.83]:
                j = round((len(e.idx) - 1) * f)
                selected.append((e, j, 0))
    return selected


@torch.no_grad()
def assess(p, loader, items, batch_size=5):
    p.eval()
    records = []
    local_fullrange = {}
    local_violations = np.zeros(6, dtype=np.int64)
    local_n = 0
    for i in range(0, len(items), batch_size):
        group = items[i : i + batch_size]
        # Identical noise for the two conditions, fixed across model checkpoints.
        noise = torch.stack(
            [
                torch.randn(
                    H,
                    32,
                    generator=torch.Generator().manual_seed(stable_number(e.name) + j),
                )
                for e, j, _ in group
            ]
        ).to("cuda")

        def pred(chunk):
            p.reset()
            with amp():
                out = p.predict_action_chunk(loader.make(chunk), noise=noise)
            return out.float().cpu().numpy()

        correct = pred([(e, j, 1 if e.other is not None else 0) for e, j, _ in group])
        if any(e.other is not None for e, _, _ in group):
            wrong = pred([(e, j, 2 if e.other is not None else 0) for e, j, _ in group])
        else:
            wrong = None
        for k, (e, j, _) in enumerate(group):
            t = int(e.idx[j])
            target = e.action[t : t + H]
            mu, sd = loader.stats[e.source]["action"]
            prediction = correct[k, : len(target)] * sd + mu
            rec = dict(
                source=e.source,
                episode=e.name,
                frame=t,
                target=target,
                prediction=prediction,
                scale=sd,
            )
            if e.source == "local":
                local_fullrange.setdefault(e.name, []).append(
                    float(
                        np.abs(
                            (prediction - target) / np.asarray([200] * 5 + [100])
                        ).mean()
                    )
                )
                local_violations += (
                    (prediction < np.asarray([-100] * 5 + [0])) | (prediction > 100)
                ).sum(axis=0)
                local_n += len(prediction)
            if e.other is not None:
                rec["wrong_prediction"] = wrong[k, : len(target)] * sd + mu
            records.append(rec)
    result = evaluate_predictions(records)
    if local_n:
        result["local_raw_actions"] = {
            "mean_error_fraction_of_full_travel": float(
                np.mean([np.mean(v) for v in local_fullrange.values()])
            ),
            "per_episode_percent_full_travel": {
                e: float(100 * np.mean(v)) for e, v in local_fullrange.items()
            },
            "out_of_range_fraction_per_joint": (local_violations / local_n).tolist(),
            "predicted_ticks": local_n,
        }
    return result


def package(p, stats, run):
    dest = run / "pretrained_model"
    dest.mkdir(exist_ok=True)
    p.config.pretrained_path = None
    p.save_pretrained(dest)
    for f in BASE.glob("policy_*"):
        if f.suffix == ".json":
            d = json.loads(f.read_text())
            for step in d["steps"]:
                cfg = step["config"]
                if step["registry_name"] == "tokenizer_processor":
                    cfg["tokenizer_name"] = VLM
                if "features" in cfg and "observation.state" in cfg["features"]:
                    cfg["features"]["observation.state"]["shape"] = [10]
            write_json(dest / f.name, d)
        else:
            vals = load_file(str(f))
            for field, k in (("observation.state", "state"), ("action", "action")):
                mu, sd = stats["local"][k]
                if field == "observation.state":
                    mu = np.r_[mu, np.asarray([0.5, 0.5, 0.15, 0.15], np.float32)]
                    sd = np.r_[sd, np.asarray([0.25, 0.25, 0.12, 0.12], np.float32)]
                for stat, value in zip(("mean", "std"), (mu, sd)):
                    if f"{field}.{stat}" in vals:
                        vals[f"{field}.{stat}"] = value.astype("float32")
                for stat in ("min", "max"):
                    if field == "observation.state" and f"{field}.{stat}" in vals:
                        vals[f"{field}.{stat}"] = np.r_[
                            vals[f"{field}.{stat}"],
                            np.full(4, int(stat == "max"), np.float32),
                        ]
            save_file(vals, str(dest / f.name))
    return dest


def train(p, args):
    run = ROOT / args.run
    if Path(args.run).name != args.run or args.run in {".", ".."}:
        raise ValueError("run must be a single directory name")
    run.mkdir(exist_ok=False)
    rows = [
        Episode(f.parent)
        for f in sorted(CACHE.glob("*/*/metadata.json"))
        if f.parent.parent.name in args.domains
        and domain_of(DATA / json.loads(f.read_text(encoding="utf-8"))["raw"])
        == f.parent.parent.name
    ]
    hold_file = ROOT / "local_hold_intervals.json"
    holds = (
        json.loads(hold_file.read_text(encoding="utf-8-sig")).get("episodes", {})
        if hold_file.exists()
        else {}
    )
    hold_anchors = []
    for e in rows:
        record = holds.get(e.name, {})
        if (
            e.source == "local"
            and e.split == "train"
            and record.get("verified_at_least_3s")
        ):
            start = record["lifted_hold_start_inclusive"]
            end = record["lifted_hold_end_exclusive"]
            j = int(np.abs(e.idx - start).argmin())
            if e.idx[j] <= start + 4 and end - start >= 45:
                hold_anchors.append((e, j, 0))
    write_json(
        run / "hold_sampling.json",
        {
            "verified_train_episodes": [e.name for e, _, _ in hold_anchors],
            "fraction_of_local_training_windows": 0.18 if hold_anchors else 0.0,
        },
    )
    if set(args.domains) != {e.source for e in rows if e.split == "train"} or set(
        args.domains
    ) != {e.source for e in rows if e.split == "val"}:
        raise ValueError(
            "Each requested domain must have training and validation episodes in the cache."
        )
    stats = get_stats(rows)
    write_json(
        run / "normalization.json",
        {
            d: {k: [v.tolist() for v in vs] for k, vs in metrics.items()}
            for d, metrics in stats.items()
        },
    )
    write_json(
        run / "split.json",
        {s: [e.name for e in rows if e.split == s] for s in ("train", "val", "test")},
    )
    print("episodes", Counter((e.source, e.split) for e in rows), flush=True)
    loader = Batches(stats, args.orient_tool_cue)
    write_json(
        run / "conditioning.json",
        dict(
            mirror_numeric_cx_in=["tools"] if args.orient_tool_cue else [],
            matched_box_ranking=args.rank,
            initial_learning_rate=args.lr,
            domain_stats="training episodes only",
        ),
    )
    pool = {s: [e for e in rows if e.source == s and e.split == "train"] for s in stats}
    target_pools = {
        s: [
            [e for e in episodes if e.info["target"] == target]
            for target in sorted(set(e.info["target"] for e in episodes))
        ]
        for s, episodes in pool.items()
    }
    mass = {"local": 0.34, "cube": 0.38, "tools": 0.14, "bowl": 0.14}
    pdom = list(pool)
    if set(pool) == {"cube", "local"}:
        mass = {"local": 0.32, "cube": 0.68}
    if args.rank and not {"tools", "cube"}.issubset(pool):
        raise ValueError("The ranking stage requires both cube and tools domains.")
    if args.warm:
        p.load_state_dict(
            torch.load(args.warm, weights_only=True, map_location="cpu"), strict=False
        )
    val = evaluation_items(rows, "val", 4 if args.dev_only else 999)
    if not val or not pool["cube"] or not pool["local"]:
        raise RuntimeError("Missing required training/validation split")
    opt = torch.optim.AdamW(
        [t for t in p.parameters() if t.requires_grad],
        lr=7e-5,
        betas=(0.9, 0.95),
        fused=True,
    )
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    history = []
    best = math.inf
    last_best = 0
    previous = None
    if args.compare_run:
        previous_run = ROOT / args.compare_run
        selected = json.loads((previous_run / "selection.json").read_text())[
            "selected_step"
        ]
        previous = next(
            r
            for r in json.loads((previous_run / "validation.json").read_text())
            if r["step"] == selected
        )
    paired_pool = {
        s: [e for e in pool.get(s, []) if e.other is not None]
        for s in ("cube", "tools")
    }
    if args.rank and any(not paired_pool[d] for d in ("tools", "cube")):
        raise ValueError(
            "The ranking stage requires validated alternative boxes from cube and tools."
        )
    with cached_mode(p):
        for step in range(args.steps + 1):
            if step:
                p.train()
                group = []
                for i in range(args.batch):
                    domain = rng.choices(pdom, weights=[mass[s] for s in pdom], k=1)[0]
                    if domain == "local" and hold_anchors and rng.random() < 0.18:
                        group.append(rng.choice(hold_anchors))
                        continue
                    e = rng.choice(rng.choice(target_pools[domain]))
                    j = rng.randrange(len(e.idx))
                    if e.source == "cube" and rng.random() < 0.4:
                        j = rng.randrange(max(1, len(e.idx) // 2))
                    group.append((e, j, 0))
                lr = (
                    args.lr
                    * min(1, step / 50)
                    * (0.20 + 0.80 * (1 + math.cos(math.pi * step / args.steps)) / 2)
                )
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with amp():
                    loss, _ = p.forward(loader.make(group))
                loss.backward()
                if args.rank and step % 2 == 0:
                    # Same observed motion and noise; ranking only uses confirmed different objects in the same first frame.
                    matched = []
                    for domain in ("tools", "tools", "tools", "cube"):
                        e = rng.choice(paired_pool[domain])
                        j = rng.randrange(max(1, len(e.idx) // 3))
                        matched.append((e, j, 1))
                    group2 = matched + [(e, j, 2) for e, j, _ in matched]
                    noise = torch.randn(len(matched), H, 32, device="cuda").repeat(
                        2, 1, 1
                    )
                    tau = (
                        0.65 + 0.34 * torch.rand(len(matched), device="cuda")
                    ).repeat(2)
                    with amp():
                        losses, _ = p.forward(
                            loader.make(group2), noise=noise, time=tau, reduction="none"
                        )
                        right, wrong = losses.chunk(2)
                        aux = (
                            0.20 * (0.05 + right - wrong).relu().mean()
                            + 0.12 * right.mean()
                        )
                    aux.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    [t for t in p.parameters() if t.requires_grad],
                    5,
                    error_if_nonfinite=True,
                )
                opt.step()
                if step == 1 or step % 25 == 0:
                    print(
                        "update",
                        step,
                        "loss",
                        round(loss.item(), 4),
                        "grad",
                        round(norm.item(), 3),
                        "vram_gib",
                        round(torch.cuda.max_memory_reserved() / 2**30, 2),
                        flush=True,
                    )
            if step % args.every and step != args.steps:
                continue
            report = assess(p, loader, val)
            cube, local = report["by_source"]["cube"], report["by_source"]["local"]
            # Keep local behavior and target following in selection; never score on test episodes.
            doms = report["by_source"]
            score = sum(mass[s] * v["mae"] for s, v in doms.items()) / sum(
                mass[s] for s in doms
            )
            paired = [v["paired_delta"] for v in doms.values() if v["paired_episodes"]]
            score -= (
                0.10
                * sum(min(0.25, max(-0.25, x)) for x in paired)
                / max(1, len(paired))
            )
            row = dict(step=step, score=score, evaluation=report, time=time.time())
            history.append(row)
            write_json(run / "validation.json", history)
            print(
                "VALID",
                step,
                score,
                "cube",
                cube["mae"],
                "local",
                local["mae"],
                "delta",
                cube.get("paired_delta"),
                flush=True,
            )
            eligible = True
            if previous:
                old = previous["evaluation"]["by_source"]
                eligible = (
                    step > 0
                    and score < previous["score"]
                    and local["mae"] <= 1.05 * old["local"]["mae"]
                    and doms["tools"]["paired_delta"] > old["tools"]["paired_delta"]
                )
            if eligible and score < best:
                best = score
                last_best = step
                weights = {
                    n: t.detach().cpu()
                    for n, t in p.named_parameters()
                    if t.requires_grad
                }
                tmp = run / "candidate.tmp"
                torch.save(weights, tmp)
                tmp.replace(run / "best_trainable.pt")
                del weights
            if step >= args.every * 5 and step - last_best >= args.every * 4:
                break
        if previous and last_best == 0:
            write_json(
                run / "selection.json",
                dict(
                    selected_step=None,
                    completed_steps=step,
                    score=None,
                    model=None,
                    reason="no candidate improved validation score and tool cue contrast while preserving local accuracy",
                    max_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                ),
            )
            write_json(
                ROOT / "final_choice.json",
                dict(
                    run=args.compare_run,
                    comparison_dir="deployment_comparison",
                    considered=args.run,
                    decision="baseline_retained_on_validation",
                ),
            )
            print("VALIDATION_SELECTION retained", args.compare_run, flush=True)
            return
        p.load_state_dict(
            torch.load(
                run / "best_trainable.pt", weights_only=True, map_location="cpu"
            ),
            strict=False,
        )
        p.eval()
        if not args.dev_only:
            test = assess(p, loader, evaluation_items(rows, "test", 999))
            write_json(run / "test.json", test)
    dest = None if args.dev_only else package(p, stats, run)
    write_json(
        run / "selection.json",
        dict(
            selected_step=last_best,
            completed_steps=step,
            score=best,
            model=str(dest),
            training_init=str(BASE),
            max_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        ),
    )
    if previous:
        write_json(
            ROOT / "final_choice.json",
            dict(
                run=args.run,
                comparison_dir="deployment_comparison_refined",
                considered=args.compare_run,
                decision="promoted_on_validation",
            ),
        )
    print("EXPORTED", dest, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cache", "train", "joint"])
    ap.add_argument(
        "--workdir",
        type=Path,
        required=True,
        help="Directory containing data/ and cached observations",
    )
    ap.add_argument(
        "--base", type=Path, required=True, help="Existing six-axis SmolVLA checkpoint"
    )
    ap.add_argument(
        "--backbone",
        type=Path,
        required=True,
        help="Local SmolVLM2 backbone and tokenizer directory",
    )
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--run", default="smolvla_box_v1")
    ap.add_argument(
        "--domains",
        nargs="+",
        choices=["cube", "local", "tools", "bowl"],
        default=["cube", "local"],
    )
    ap.add_argument("--warm", type=Path)
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--orient-tool-cue", action="store_true")
    ap.add_argument("--compare-run")
    ap.add_argument("--lr", type=float, default=7e-5)
    args = ap.parse_args()
    if (
        min(args.steps, args.every, args.batch) < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        ap.error("steps, every, batch and learning rate must be positive")
    if args.mode != "cache" and not {"cube", "local"}.issubset(args.domains):
        ap.error(
            "Training and checkpoint selection require the cube and local domains."
        )
    if (args.rank or args.compare_run) and not {"tools", "cube", "local"}.issubset(
        args.domains
    ):
        ap.error("Ranking or comparison also requires the tools domain.")
    ROOT = args.workdir.resolve(strict=True)
    DATA, CACHE = ROOT / "data", ROOT / "vision_cache_384"
    BASE = args.base.resolve(strict=True)
    VLM = str(args.backbone.resolve(strict=True))
    policy = model_load(BASE)
    if args.mode in ("cache", "joint"):
        prepare_loop(policy, args.watch, args.domains)
    if args.mode in ("train", "joint"):
        train(policy, args)
