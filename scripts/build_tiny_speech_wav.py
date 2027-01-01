#!/usr/bin/env python3
"""Build the tiny self-contained text-to-speech WAV workflow fixture.

Emit independent v3 tensor programs with a named prompt processor, tokenizer
and buffered or transactional audio interfaces. The base program exposes WAV, PCM16 and
float32 delivery of one waveform. The other packages exercise selection
among multiple waveforms and processors.

Contract exercised by the runtime tests:

  vocoder: prompt_tokens[batch, seq] (int64)
        -> audio[batch, 2, 64]   (float32, finite, |sample| <= 0.5)

  audio[0, 0, i] = 0.5 * sin(2*pi * (i/64 + 0.001*mean(tokens)))
  audio[0, 1, i] = 0.4 * sin(2*pi * (i/64 + 0.5 + 0.001*mean(tokens)))

The waveform values only have to be deterministic and finite; the fixture proves
the *contract* (prompt tokens in, buffered PCM16 WAV out), not audio quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnxscript import ir

SAMPLES = 64
CHANNELS = 2
TARGET_SAMPLE_RATE = 24000
SOURCE_SAMPLE_RATE = 48000
TWO_PI = float(2.0 * np.pi)


def tensor_value(name: str, dtype: ir.DataType, shape: list[int | str]) -> ir.Value:
    return ir.Value(name=name, type=ir.TensorType(dtype), shape=ir.Shape(shape))


def node(
    op_type: str,
    inputs: list[ir.Value],
    output: str,
    *,
    attributes: tuple[ir.Attr, ...] | list[ir.Attr] = (),
) -> ir.Node:
    return ir.Node("", op_type, inputs, attributes, outputs=[ir.Value(name=output)])


def constant(name: str, array: np.ndarray) -> ir.Node:
    return node(
        "Constant",
        [],
        name,
        attributes=[ir.AttrTensor("value", ir.Tensor(array, name=f"{name}_value"))],
    )


def save_model(model: ir.Model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ir.save(model, path, format="textproto")
    onnx.checker.check_model(ir.to_proto(model))


def _build_vocoder(path: Path, *, dual_output: bool) -> None:
    prompt_tokens = tensor_value(
        "prompt_tokens", ir.DataType.INT64, ["batch", "sequence"]
    )

    # Register the immutable waveform table for sharing across worker sessions.
    table = (np.arange(SAMPLES, dtype=np.float32) / SAMPLES).reshape(1, 1, SAMPLES)
    ramp = ir.Value(name="ramp", const_value=ir.tensor(table, name="ramp"))
    mean_scale = constant("mean_scale", np.array(0.001, dtype=np.float32))
    two_pi = constant("two_pi", np.array(TWO_PI, dtype=np.float32))
    channel_shift = constant("channel_shift", np.array(0.5, dtype=np.float32))
    amplitude0 = constant("amplitude0", np.array(0.5, dtype=np.float32))
    amplitude1 = constant("amplitude1", np.array(0.4, dtype=np.float32))
    unsqueeze_axes = constant("unsqueeze_axes", np.array([2], dtype=np.int64))
    # ReduceMean moved `axes` from an attribute to an input in opset 18, so the
    # reduced axis is supplied as an int64 tensor input (opset-29 schema).
    reducemean_axes = constant("reducemean_axes", np.array([1], dtype=np.int64))

    # Reduce the prompt tokens to a per-row scalar so the emitted waveform is a
    # deterministic, bounded function of the request.
    tokens_f = node(
        "Cast",
        [prompt_tokens],
        "tokens_f",
        attributes=[ir.AttrInt64("to", ir.DataType.FLOAT.value)],
    )
    mean = node(
        "ReduceMean",
        [tokens_f.outputs[0], reducemean_axes.outputs[0]],
        "mean",
        attributes=[ir.AttrInt64("keepdims", 1)],
    )
    mean_scaled = node("Mul", [mean.outputs[0], mean_scale.outputs[0]], "mean_scaled")
    # [batch, 1] -> [batch, 1, 1] so it broadcasts across the sample axis.
    mean_col = node(
        "Unsqueeze", [mean_scaled.outputs[0], unsqueeze_axes.outputs[0]], "mean_col"
    )

    # Channel 0: 0.5 * sin(2*pi * (ramp + mean)).
    phase0 = node("Add", [ramp, mean_col.outputs[0]], "phase0")
    angle0 = node("Mul", [phase0.outputs[0], two_pi.outputs[0]], "angle0")
    sin0 = node("Sin", [angle0.outputs[0]], "sin0")
    channel0 = node("Mul", [sin0.outputs[0], amplitude0.outputs[0]], "channel0")

    # Channel 1: 0.4 * sin(2*pi * (ramp + 0.5 + mean)) so the channels differ.
    phase1 = node("Add", [phase0.outputs[0], channel_shift.outputs[0]], "phase1")
    angle1 = node("Mul", [phase1.outputs[0], two_pi.outputs[0]], "angle1")
    sin1 = node("Sin", [angle1.outputs[0]], "sin1")
    channel1 = node("Mul", [sin1.outputs[0], amplitude1.outputs[0]], "channel1")

    audio = node(
        "Concat",
        [channel0.outputs[0], channel1.outputs[0]],
        "audio",
        attributes=[ir.AttrInt64("axis", 1)],
    )
    audio.outputs[0].type = ir.TensorType(ir.DataType.FLOAT)
    audio.outputs[0].shape = ir.Shape(["batch", CHANNELS, SAMPLES])

    nodes = [
        mean_scale,
        two_pi,
        channel_shift,
        amplitude0,
        amplitude1,
        unsqueeze_axes,
        reducemean_axes,
        tokens_f,
        mean,
        mean_scaled,
        mean_col,
        phase0,
        angle0,
        sin0,
        channel0,
        phase1,
        angle1,
        sin1,
        channel1,
        audio,
    ]
    outputs = [audio.outputs[0]]

    if dual_output:
        # Expose channel 0 alone as a second, mono [batch, 1, SAMPLES] output so
        # a workflow can publish two independently selectable waveforms.
        waveform = node("Identity", [channel0.outputs[0]], "waveform")
        waveform.outputs[0].type = ir.TensorType(ir.DataType.FLOAT)
        waveform.outputs[0].shape = ir.Shape(["batch", 1, SAMPLES])
        nodes.append(waveform)
        outputs.append(waveform.outputs[0])

    graph = ir.Graph(
        [prompt_tokens],
        outputs,
        nodes=nodes,
        initializers=[ramp],
        opset_imports={"": 29},
        name="tiny_speech_wav_vocoder",
    )
    save_model(
        ir.Model(graph, ir_version=11, producer_name="nxrt tiny-speech-wav fixture"),
        path,
    )


# A generic text-assembly program. It contains only literal punctuation and the
# two request fields with model-agnostic text transforms - no model-family
# tokens, tags, or guidance rows. Without `guidance_rows`, `token_rows` returns a
# single row, so the vocoder receives a batch-of-one prompt.
SPEECH_PROCESSOR = {
    "max_input_tokens": 256,
    "max_output_units": 64,
    "state_advance_units": 0,
    "segments": [
        {
            "field": "instructions",
            "transforms": [
                {"kind": "strip_markdown"},
                {"kind": "collapse_newlines"},
            ],
        },
        {"literal": " "},
        {
            "field": "input",
            "transforms": [
                {"kind": "collapse_newlines"},
            ],
        },
    ],
}

# A tiny, generic WordLevel tokenizer. It resolves unknown words to `<unk>` so an
# arbitrary assembled prompt always tokenizes. This is not a model-specific
# vocabulary; it is the shared tiny tokenizer used across nxrt fixtures.
TOKENIZER = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": {
        "type": "TemplateProcessing",
        "single": [
            {"SpecialToken": {"id": "<bos>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "<eos>", "type_id": 0}},
        ],
        "pair": [
            {"SpecialToken": {"id": "<bos>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "<eos>", "type_id": 0}},
            {"Sequence": {"id": "B", "type_id": 1}},
            {"SpecialToken": {"id": "<eos>", "type_id": 1}},
        ],
        "special_tokens": {
            "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]},
            "<eos>": {"id": "<eos>", "ids": [3], "tokens": ["<eos>"]},
        },
    },
    "decoder": None,
    "model": {
        "type": "WordLevel",
        "vocab": {
            "<pad>": 0,
            "<unk>": 1,
            "<bos>": 2,
            "<eos>": 3,
            "hello": 4,
            "world": 5,
            "the": 6,
            "quick": 7,
            "brown": 8,
            "fox": 9,
            "jumps": 10,
            "over": 11,
            "lazy": 12,
            "dog": 13,
            ".": 14,
            ",": 15,
        },
        "unk_token": "<unk>",
    },
}


def audio_view(
    output: str,
    channels: int,
    rate: int,
    source: int,
    container: str = "wav",
    encoding: str = "pcm_s16_le",
    delivery: str = "buffered",
) -> dict:
    return {
        "program": "render",
        "contract": "pkg.nxrt.audio@1",
        "parameters": {
            "output": output,
            "delivery": delivery,
            "channels": channels,
            "sample_rate_hz": rate,
            "source_sample_rate_hz": source,
            "container": container,
            "encoding": encoding,
        },
    }


def document(*, dual_output: bool, stereo_wav: bool, second_processor: bool) -> dict:
    speak = {
        "program": "render",
        "contract": "pkg.nxrt.text.assembly@1",
        "parameters": {
            "tokens": "prompt",
            "tokenizer": "words.json",
            "processor": "prompt.json",
            "add_special_tokens": True,
            "max_utf8_bytes": 8192,
        },
    }
    interfaces = {"speak": speak}
    if second_processor:
        interfaces["alternate"] = speak
    stereo = ("samples", CHANNELS, TARGET_SAMPLE_RATE, SOURCE_SAMPLE_RATE)
    if stereo_wav:
        interfaces["download"] = audio_view(*stereo)
        interfaces["speaker"] = audio_view(*stereo, "raw")
    interfaces["edit"] = audio_view(*stereo, "raw", "pcm_f32_le")
    ports = {"audio": "samples"}
    channels = {"samples": CHANNELS}
    if dual_output:
        ports["waveform"] = "mono"
        channels["mono"] = 1
        interfaces["voice"] = audio_view("mono", 1, 16000, 16000)
    invoke = {
        "component": "sound",
        "inputs": {"prompt_tokens": "prompt"},
        "outputs": {port: f"result.{name}" for port, name in ports.items()},
    }
    return {
        "schema_version": "v3",
        "default": "render",
        "components": {"sound": {"graph": "render.onnx.textproto"}},
        "programs": {
            "render": {
                "inputs": {
                    "prompt": {"dtype": "int64", "shape": ["batch", "sequence"]}
                },
                "outputs": {
                    name: {"dtype": "float32", "shape": ["batch", count, SAMPLES]}
                    for name, count in channels.items()
                },
                "body": [
                    {"invoke": invoke},
                    *[
                        {"emit": {"output": name, "value": f"result.{name}"}}
                        for name in ports.values()
                    ],
                ],
            }
        },
        "interfaces": interfaces,
    }


def streaming_document() -> dict:
    """Drive one independent vocoder call per committed-response window."""
    result = document(dual_output=False, stereo_wav=True, second_processor=False)
    program = result["programs"]["render"]
    program["publication"] = "provisional_revisions"
    program["constants"] = {
        "count": {"dtype": "int64", "shape": [1], "fill": 3},
        "active": {"dtype": "bool", "shape": [], "fill": True},
        "empty": {"dtype": "float32", "shape": [1, CHANNELS, 0], "fill": 0.0},
    }
    program["outputs"]["samples"] = {
        "dtype": "float32",
        "shape": [1, CHANNELS, "frames"],
        "family": "revisions",
        "protocol": "org.example.chunks@1",
    }
    invoke, append = program["body"]
    append["emit"].update(mode="append", axis=2)
    program["body"] = [
        {"emit": {"output": "samples", "value": "empty"}},
        {"loop": {"limit": "count", "while": "active", "body": [invoke, append]}},
        {"emit": {"output": "samples", "mode": "finalize"}},
    ]
    views = result["interfaces"]
    del views["download"]
    for key, encoding in [("speaker", "pcm_s16_le"), ("edit", "pcm_f32_le")]:
        views[key] = audio_view(
            "samples",
            CHANNELS,
            SOURCE_SAMPLE_RATE,
            SOURCE_SAMPLE_RATE,
            "raw",
            encoding,
            "streaming",
        )
    return result


def write_package(
    output: Path,
    *,
    dual_output: bool = False,
    stereo_wav: bool = True,
    second_processor: bool = False,
    streaming: bool = False,
) -> None:
    if streaming and (dual_output or second_processor or not stereo_wav):
        raise ValueError("select a standalone streaming fixture")
    metadata = (
        streaming_document()
        if streaming
        else document(
            dual_output=dual_output,
            stereo_wav=stereo_wav,
            second_processor=second_processor,
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    if (output / "inference_metadata.yaml").exists():
        raise ValueError(
            f"{output} already declares YAML metadata, select a clean directory"
        )
    _build_vocoder(output / "render.onnx.textproto", dual_output=dual_output)
    for name, data in [
        ("prompt.json", SPEECH_PROCESSOR),
        ("words.json", TOKENIZER),
        ("inference_metadata.json", metadata),
    ]:
        (output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"wrote fixture to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tests/fixtures/programs/speech_wav"),
        help="base package directory, with four variants written alongside it",
    )
    parser.add_argument(
        "--ort-references",
        type=Path,
        help="write checked opset 28 test oracles outside the deployed programs",
    )
    args = parser.parse_args()
    base = args.output
    write_package(base)
    write_package(base.with_name("speech_pcm_stream"), streaming=True)
    write_package(
        base.with_name("speech_wav_mixed_audio"), dual_output=True, stereo_wav=False
    )
    write_package(base.with_name("speech_wav_two_audio"), dual_output=True)
    write_package(base.with_name("speech_wav_two_adapters"), second_processor=True)
    if args.ort_references:
        if __package__:
            from .tiny_onnx import ort_reference_bytes
        else:
            from tiny_onnx import ort_reference_bytes

        args.ort_references.mkdir(parents=True, exist_ok=True)
        for package in [base, base.with_name("speech_wav_two_audio")]:
            graph = package / "render.onnx.textproto"
            key = hashlib.sha256(graph.read_bytes()).hexdigest()
            reference = onnx.load_from_string(ort_reference_bytes(graph))
            onnx.save(
                reference,
                args.ort_references / f"{key}.onnx.textproto",
                format="textproto",
            )


if __name__ == "__main__":
    main()
