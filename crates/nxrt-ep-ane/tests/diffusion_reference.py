"""Prepare the opt-in SD 1.5 feedback regression with unmodified ONNX components."""

import argparse
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("unet", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(10, os.cpu_count() or 1)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

    def session(path):
        return ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )

    # Empty prompt and "a photo of an astronaut" in the SD 1.5 CLIP vocabulary.
    ids = np.full((2, 77), 49407, dtype=np.int32)
    ids[:, 0] = 49406
    ids[1, 1:6] = [320, 1125, 539, 550, 18376]
    context = session(args.encoder).run(None, {"input_ids": ids})[0]
    context.tofile(args.output / "context.f32")
    betas = np.linspace(np.sqrt(0.00085), np.sqrt(0.012), 1000) ** 2
    sigma = np.sqrt(1 / np.cumprod(1 - betas) - 1)
    times = np.linspace(999, 0, 20)
    sigmas = np.append(np.interp(times, np.arange(1000), sigma), 0)
    scales = np.sqrt(1 + sigmas[:-1] ** 2)
    deltas = np.diff(sigmas)
    schedule = np.stack([times, scales, deltas], axis=1).astype("<f4")
    schedule.tofile(args.output / "schedule.f32")
    noise = np.random.default_rng(1234).standard_normal((1, 4, 64, 64))
    x = noise.astype("<f4") * np.float32(sigmas[0])
    x.tofile(args.output / "latent.f32")
    unet = session(args.unet)
    for time, scale, delta in schedule:
        feeds = {
            "sample": np.repeat(x / scale, 2, axis=0),
            "timestep": np.array([time]),
            "encoder_hidden_states": context,
        }
        negative, positive = unet.run(None, feeds)[0]
        x = x + delta * (negative + 7.5 * (positive - negative))
    image = session(args.decoder).run(None, {"latent_sample": x / 0.18215})[0]
    if not np.isfinite(image).all():
        raise ValueError("nonfinite reference image")
    image.tofile(args.output / "image.f32")


if __name__ == "__main__":
    main()
