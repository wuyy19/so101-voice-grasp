"""Predict a 50 × 6 chunk from a local fine-tuned checkpoint and recorded RGB frames."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from so101_grasp import JOINTS, TASK
from so101_grasp.conditioning import live_inputs

IMAGE_KEYS = tuple(f"observation.images.camera{i}" for i in (1, 2, 3))


def predict(checkpoint, backbone, prepared, *, device, seed):
    # The backbone and tokenizer of the original training machine are relocated
    # in memory. All inference, including processor setup, uses local assets.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    ckpt = checkpoint.resolve(strict=True)
    backbone = backbone.resolve(strict=True)
    cfg = PreTrainedConfig.from_pretrained(ckpt, local_files_only=True)
    if (
        cfg.type != "smolvla"
        or tuple(cfg.image_features) != IMAGE_KEYS
        or tuple(cfg.input_features["observation.state"].shape) != (10,)
        or tuple(cfg.action_feature.shape) != (6,)
        or cfg.chunk_size != 50
        or tuple(cfg.resize_imgs_with_padding) != (384, 384)
    ):
        raise ValueError(
            "Expected the 3-view, 10-state, 384px SmolVLA checkpoint with 50 × 6 outputs."
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA is unavailable. Choose --device cpu or install a CUDA build of PyTorch."
        )
    cfg.pretrained_path = ckpt
    cfg.vlm_model_name = str(backbone)
    cfg.device = device
    torch.set_float32_matmul_precision("high")
    policy = SmolVLAPolicy.from_pretrained(
        str(ckpt), config=cfg, local_files_only=True
    ).eval()
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=str(ckpt),
        preprocessor_overrides={
            "device_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": str(backbone)},
        },
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    front, wrist, reference, state = prepared
    raw = {"observation.state": torch.from_numpy(state.copy()), "task": TASK}
    for key, rgb in zip(IMAGE_KEYS, (front, wrist, reference)):
        raw[key] = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255)
    with torch.inference_mode():
        batch = pre(raw)
        if any(
            tuple(batch[key].shape) != (1, 3, 144, 192) for key in IMAGE_KEYS
        ) or tuple(batch["observation.state"].shape) != (1, 10):
            raise ValueError(
                "Checkpoint processor changed the expected camera or state layout."
            )
        tokenizer = next(
            step.input_tokenizer
            for step in pre.steps
            if hasattr(step, "input_tokenizer")
        )
        expected = tokenizer(
            TASK + "\n",
            padding="max_length",
            max_length=48,
            truncation=True,
            return_tensors="pt",
        )
        for key, reference_key in (
            (OBS_LANGUAGE_TOKENS, "input_ids"),
            (OBS_LANGUAGE_ATTENTION_MASK, "attention_mask"),
        ):
            if not torch.equal(
                batch[key].cpu(), expected[reference_key].to(batch[key].dtype)
            ):
                raise ValueError(
                    "Checkpoint tokenizer or padding differs from training."
                )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((1, 50, cfg.max_action_dim), generator=generator).to(device)
        policy.reset()
        amp = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device == "cuda" and torch.cuda.is_bf16_supported()
            else nullcontext()
        )
        with amp:
            encoded = policy.predict_action_chunk(batch, noise=noise)
        actions = post(encoded.float()).detach().float().cpu().numpy()
    if actions.shape != (1, 50, 6) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid action chunk: {actions.shape}")
    return actions[0]


def read_rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Fine-tuned pretrained_model directory.",
    )
    parser.add_argument(
        "--backbone",
        type=Path,
        required=True,
        help="Local SmolVLM config, processor and tokenizer directory.",
    )
    parser.add_argument(
        "--front", type=Path, required=True, help="Current fixed-camera RGB image."
    )
    parser.add_argument(
        "--wrist", type=Path, required=True, help="Current wrist-camera RGB image."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Unmarked first fixed-camera frame for this trial.",
    )
    parser.add_argument(
        "--box",
        nargs=4,
        type=int,
        required=True,
        metavar=("L", "T", "R", "B"),
        help="Inclusive pixel box on the reference.",
    )
    parser.add_argument(
        "--state",
        nargs=6,
        type=float,
        required=True,
        metavar="POS",
        help="Normalized policy joints, in the published joint order.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="JSON file receiving the six normalized setpoints for each step.",
    )
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be an unsigned 64-bit integer.")
    if args.out.exists():
        parser.error("Output file already exists; choose a new path.")
    frames = [read_rgb(p) for p in (args.front, args.wrist, args.reference)]
    prepared = live_inputs(*frames, args.box, args.state)
    actions = predict(
        args.checkpoint, args.backbone, prepared, device=args.device, seed=args.seed
    )
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(
            {"joint_order": JOINTS, "seed": args.seed, "actions": actions.tolist()},
            out,
            indent=2,
            allow_nan=False,
        )
        out.write("\n")
    print(f"Saved {actions.shape[0]} six-joint setpoints to {args.out}.")


if __name__ == "__main__":
    main()
