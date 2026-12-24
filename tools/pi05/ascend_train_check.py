"""Check one Ascend trainer through the Python binding, without a tensor framework.

Set PYTHONPATH to the repository and FRT_TRAIN_LIB to the Ascend build.
Run with --abi-only for rejection checks without a device or checkpoint.
With --checkpoint model.safetensors --dir SCRATCH, a temporary training state
takes about 20 GB. Compare step two of the live trainer and a fresh restore,
including a SHA-256 digest over every byte of each parameter, gradient and
moment. Only the optional --save-reference DIR output survives the run.

The optional dump holds the engine's first batch and pre-clip gradients in
the openpi dump layout and its mean loss in meta.json. --reference-only
runs just the first forward and backward. The two steps use synthetic data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from flashrt_train import device
from flashrt_train.batches import BatchSet, lr_at, write_synthetic
from flashrt_train.native import ABI_VERSION, Trainer
from flashrt_train.train_state import CHUNK_BYTES, load_training_state, save_training_state


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def abi_controls():
    # Each rejection must come from the Ascend config, before the loader.
    for options, reason in (
        ({"device": 1}, "Ascend supports device 0"),
        ({"profile": "all_bf16"}, "openpi_bf16"),
        ({"objective": "policy"}, "flow_matching"),
        ({"adamw": "fused_fp32_master"}, "foreach"),
        ({"cameras": 0}, "cameras"),
        ({"text_tokens": 0}, "text_tokens"),
        ({"image_frames": 2}, "single frame"),
        ({"weight_decay": float("nan")}, "AdamW"),
    ):
        try:
            with Trainer("missing.safetensors", **options):
                raise AssertionError(f"accepted {options}")
        except RuntimeError as exc:
            require(reason in str(exc), f"wrong rejection for {options}: {exc}")
    print(f"[PASS] Python ABI {ABI_VERSION} and Ascend configuration controls", flush=True)


def check_layout(trainer):
    params = trainer.params()
    require(trainer.prefix_len() == 3 * 256 + 200 and trainer.suffix_len == 50, "unexpected sequence length")
    require(trainer.optimizer_steps == 0 and trainer.comm_world() == 1, "expected a new single-device trainer")
    require(len(params) == len({p.name for p in params}) == 812, "unexpected public parameter layout")
    require(sum(p.grad is not None for p in params) == 805, "unexpected number of gradients")
    require(sum(p.dtype == "f32" for p in params) == 122, "unexpected openpi_bf16 profile")
    for p in params:
        state = trainer.has_optimizer and p.grad is not None
        require(bool(p.exp_avg) == bool(p.exp_avg_sq) == state and not p.master, f"wrong states for {p.name}")
        if state:
            require(p.state_dtype == p.dtype and trainer.state_range(p.index) == (0, p.nbytes), p.name)
    idx = trainer.param_index("model.action_out_proj.bias")
    require(idx >= 0 and params[idx].shape == (32,) and params[idx].dtype == "f32", "unexpected action head")
    return idx


def step_inputs(trainer, batch, stack):
    def upload(array):
        result = device.from_numpy(trainer, array)
        stack.callback(result.free)
        return result

    return {
        "images": [upload(image) for image in batch["images"]],
        "lang_tokens": upload(batch["tokens"]),
        "lang_masks": batch["masks"],
        "actions": upload(batch["actions"]),
        "actions_dtype": "f32",
        "noise": upload(batch["noise"]),
        "time": batch["time"],
    }


def chunks(trainer, address, size, buffer):
    for start in range(0, size, buffer.nbytes):
        view = buffer[:min(size - start, buffer.nbytes)]
        trainer.copy(view, address + start, view.nbytes)
        yield view


def fingerprints(trainer):
    # The ABI exposes device addresses for the four fields. Copy bounded
    # slices, even for the tied embedding. Keep the field names for diagnosis.
    buffer = np.empty(CHUNK_BYTES, np.uint8)
    digests = {}
    total = 0
    for p in trainer.params():
        for field in ("data", "grad", "exp_avg", "exp_avg_sq"):
            address = getattr(p, field)
            if address is None:
                continue
            digest = hashlib.sha256()
            for view in chunks(trainer, address, p.nbytes, buffer):
                digest.update(view)
            digests[p.name, field] = digest.hexdigest()
            total += p.nbytes
    require(len(digests) == 812 + 805 * 3, "missing fields in state comparison")
    print(f"hashed {len(digests)} fields, {total} bytes", flush=True)
    return digests


def tensor_header(file, tensors):
    # Safetensors places a padded JSON index before packed tensor bytes.
    # Stream the data after it, avoiding a second copy of the largest shard.
    header, offset = {}, 0
    for name, dtype, shape, size in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    file.write(struct.pack("<Q", len(raw)))
    file.write(raw)


def save_reference(trainer, batch, result, directory, seed):
    # Expand the exact BF16 pixel codes to FP32 for the openpi host.
    # The model's state is not an input to the native pi0.5 schedule.
    inputs = {k: batch[k] for k in ("actions", "noise", "time")}
    inputs.update(lang_tokens=batch["tokens"], lang_masks=batch["masks"], state=np.zeros((1, 32), np.float32))
    for cam, pixels in enumerate(batch["images"]):
        inputs[f"image_{cam}"] = (pixels.astype(np.uint32) << 16).view(np.float32)
        inputs[f"image_mask_{cam}"] = np.ones(1, np.uint8)
    types = {"float32": "F32", "int64": "I64", "uint8": "U8"}
    with (directory / "inputs.safetensors").open("xb") as f:
        tensor_header(f, [(k, types[v.dtype.name], v.shape, v.nbytes) for k, v in inputs.items()])
        for v in inputs.values():
            f.write(v)

    index, names = {}, {}
    buffer = np.empty(CHUNK_BYTES, np.uint8)
    groups = []
    size = 0
    for p in trainer.params():
        if p.grad is None:
            continue
        name = p.name.removeprefix("model.")
        if name == "paligemma_with_expert.paligemma.lm_head.weight":
            name = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        require(name not in names, f"duplicate gradient {name}")
        names[name] = p.name
        if not groups or size + p.nbytes > 1 << 30:
            groups.append([])
            size = 0
        groups[-1].append((name, p))
        size += p.nbytes
    for i, group in enumerate(groups):
        filename = f"grads-{i:03d}.safetensors"
        with (directory / filename).open("xb") as f:
            tensor_header(f, [(name, p.dtype.upper(), p.shape, p.nbytes) for name, p in group])
            for name, p in group:
                index[name] = filename
                for view in chunks(trainer, p.grad, p.nbytes, buffer):
                    f.write(view)
    meta = {
        "source": "FlashRT-Train Ascend",
        "seed": seed,
        "config": {"action_dim": 32, "action_horizon": 50, "max_token_len": 200, "pi05": True, "dtype": "bfloat16"},
        "params_with_grad": len(index),
        "engine_names": names,
        "losses_after_forward_mean": result.loss_mean,
    }
    (directory / "grads.index.json").write_text(json.dumps(index, indent=1) + "\n")
    (directory / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[PASS] wrote first-step inputs, loss and {len(index)} pre-clip gradients to {directory}", flush=True)


def step(trainer, batch, number, args):
    lr = lr_at(number - 1)
    with ExitStack() as stack:
        inputs = step_inputs(trainer, batch, stack)
        if args.save_reference and number == 1:
            result = trainer.forward_backward(**inputs)
            require(result.optimizer_steps == trainer.optimizer_steps == 0, "backward advanced optimizer")
        else:
            result = trainer.step(**inputs, lr=lr)
        trainer.synchronize()
    missing = trainer.unproduced_gradients()
    require(not missing, f"missing gradients: {missing[:5]}")
    require(math.isfinite(result.loss_mean) and result.loss_mean > 0, "invalid loss")
    if args.save_reference and number == 1:
        save_reference(trainer, batch, result, args.save_reference, args.seed)
        if args.reference_only:
            print(f"[PASS] first backward loss={result.loss_mean:.17g}", flush=True)
            return
        loss = result.loss_mean
        result = trainer.optimizer_step(lr)
        result.loss_mean = loss

    require(trainer.optimizer_steps == result.optimizer_steps == number, "wrong optimizer step")
    norm = result.grad_total_norm
    require(math.isfinite(norm) and norm > 0, "invalid gradient norm")
    clip = min(1.0, float(np.float32(1) / (np.float32(norm) + np.float32(1e-6))))
    require(clip == result.clip_coefficient and clip > 0, "wrong clip coefficient")
    print(f"step={number} lr={lr:.10g} loss={result.loss_mean:.17g} norm={norm:.9g} clip={clip:.9g}", flush=True)
    return struct.pack("<dffq", result.loss_mean, norm, clip, number)


def run(args, scratch):
    write_synthetic(scratch, batches=2, batch=1, cameras=3, text_tokens=200, images="bf16", seed=args.seed)
    batches = BatchSet(scratch)
    settings = {"device": 0, "shard_optimizer": False, "arena_bytes": 16 << 30}
    with Trainer(args.checkpoint, optimizer=not args.reference_only, **settings) as trainer:
        index = check_layout(trainer)
        step(trainer, batches.read(0), 1, args)
        if args.reference_only:
            return
        meta = save_training_state(trainer, scratch, extra={"seed": args.seed, "next_batch": 1})
        require(len(meta["pieces"]) == 805 * 3, "incomplete training state")
        print(f"saved step one to disk ({meta['bytes']} bytes)", flush=True)
        expected = step(trainer, batches.read(1), 2, args)
        before = fingerprints(trainer)

    with Trainer(args.checkpoint, **settings) as trainer:
        require(index == check_layout(trainer), "different parameter order after reopening")
        saved = load_training_state(trainer, scratch)
        require(saved["extra"] == meta["extra"] and trainer.optimizer_steps == 1, "wrong restored state")
        actual = step(trainer, batches.read(saved["extra"]["next_batch"]), 2, args)
        require(actual == expected, "resumed step result differs")
        after = fingerprints(trainer)
        require(before.keys() == after.keys(), "different fields after resume")
        for field, value in before.items():
            require(value == after[field], f"resumed {field} differs")
        # A reset must be visible in the same optimizer state we compared.
        control = np.empty(32, np.float32)
        for which in (0, 1):
            trainer.read_state(index, which, control)
            require(np.isfinite(control).all() and control.any(), "missing action bias moments")
        trainer.reset_optimizer_state()
        require(trainer.optimizer_steps == 0, "optimizer reset left step count")
        for which in (0, 1):
            trainer.read_state(index, which, control)
            require(not control.any(), "optimizer reset left stale moments")
    print("[PASS] disk resume matched loss, norm, clip, steps and all parameter, gradient and moment digests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--abi-only", action="store_true")
    source.add_argument("--checkpoint", help="public pi05_base model.safetensors")
    parser.add_argument("--dir", type=Path, help="parent of the temporary training state")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--save-reference", "--save", type=Path, help="new directory for pre-clip engine output")
    parser.add_argument("--reference-only", action="store_true", help="stop after dumping the first backward")
    args = parser.parse_args()
    if args.reference_only and not args.save_reference:
        parser.error("--reference-only needs --save-reference")
    if args.abi_only and args.save_reference:
        parser.error("--save-reference needs --checkpoint")
    abi_controls()
    if args.abi_only:
        return
    if args.dir:
        args.dir.mkdir(parents=True, exist_ok=True)
    if args.save_reference:
        args.save_reference.mkdir(parents=True, exist_ok=True)
        require(not any(args.save_reference.iterdir()), "reference directory must be empty")
    with tempfile.TemporaryDirectory(dir=args.dir, prefix="ascend-train-") as scratch:
        run(args, scratch)


if __name__ == "__main__":
    main()
