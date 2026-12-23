"""Regenerate the weight-free Native ACE package used by cargo test."""

import json
import tempfile
from pathlib import Path

import ace_music_audio_workflow as audio
import ace_music_generation as generation
import build_ace_music_audio_workflow_fixture as tiny
import export_precision
import onnx
import onnx_ir as ir
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "examples/inference_metadata/catalogue/27-ace-music-v1-flash-caption-to-audio.yaml"
)
DEST = ROOT / "crates/nxrt-engine/tests/fixtures/ace-music"


def condition(op, tokens, frames):
    # Distinct reproducible quantiles make a rotated draw sequence observable.
    positions = op.Range(0, op.Squeeze(frames, [0]), 1)
    draws = op.Div(
        op.Cast(op.Mod(op.Mul(positions, [7]), [17]), to=ir.DataType.FLOAT), [17.0]
    )
    return (
        op.Identity(tokens),
        op.Identity(tokens),
        op.Identity(tokens),
        op.ConstantOfShape(op.Concat(frames, [128], axis=0)),
        draws,
        op.Expand([0], frames),
    )


def prelude(op, ids, state):
    hidden = op.Cast(op.Unsqueeze(ids, [2]), to=ir.DataType.FLOAT)
    return op.Add(hidden, state), op.Identity(hidden), op.Add(state, [1.0])


def coda(op, hidden):
    # Generate the vocabulary axis in graph, without an embedding table.
    last = op.Slice(hidden, [-1], [2**31 - 1], [1])
    ranks = op.Cast(op.Range(0, generation.CODE_COUNT, 1), to=ir.DataType.FLOAT)
    return (
        op.Neg(op.Div(op.Abs(op.Sub(ranks, op.Mod(last, [64.0], fmod=1))), [50.0])),
    )


def prepare(op, prompt, lyrics, codes):
    # A different velocity per code makes dropped or duplicated frames visible.
    frames = op.Shape(codes)
    values = op.Unsqueeze(op.Cast(codes, to=ir.DataType.FLOAT), [1])
    return (
        op.ConstantOfShape([1, 1, 2048]),
        op.ConstantOfShape(op.Concat(frames, [6144], axis=0)),
        op.Expand(op.Div(values, [256.0]), op.Concat(frames, [2048], axis=0)),
    )


def decode(op, latent):
    channel = op.Slice(latent, [0], [1], [2])
    samples = op.Reshape(op.Tile(channel, [1, 1, 1920]), [1, 1, -1])
    return (op.Concat(samples, op.Neg(samples), axis=1),)


def _build(out, dest):
    package = yaml.safe_load(SOURCE.read_text())
    package["hardware_requirements"]["max_activation_memory_mb"] = 16
    pipeline = package["pipeline"]
    root = pipeline["workflow"]
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    (out / "tokenizer.json").write_text(tokenizer.to_str(), encoding="utf-8")
    package["package"] = {
        "tokenizer": {
            "algorithm": "bpe",
            "vocab_size": len(vocab),
            "byte_level": True,
            "artifacts": [{"location": "tokenizer.json"}],
        }
    }
    # The streaming transformer fixture covers KV/SSM state. This scalar LM
    # carries a single recurrent value along with the score, token and cursor.
    service = root["serving"]["state_service"]
    group = service["groups"]["prelude_conv"]
    service["groups"] = {"prelude_conv": group}
    port = group["binding"]["port_templates"]["lm_prelude"][0]
    port["contract"]["shape"] = ["batch", 1, 1]
    port["layers"]["indices"] = [0]
    loop = root["steps"][1]
    loop["carried_groups"] = ["prelude_conv"]
    for step in loop["steps"]:
        step.pop("state_groups", None)
    loop["steps"][0]["state_groups"] = ["prelude_conv"]
    models_by_name = {
        "condition": condition,
        "lm_prelude": prelude,
        "lm_recurrent_block": lambda op, state, write: (op.Add(state, write),),
        "lm_coda": coda,
        "prompt_encoder": tiny._encode,
        "lyrics_encoder": tiny._encode,
        "dit_prepare": prepare,
        "dit_step": tiny._velocity,
        "audio_decoder": decode,
    }
    for name, fn in models_by_name.items():
        ports = root["components"][name]["ports"]
        for side in ("inputs", "outputs"):
            for port in ports[side].values():
                if name.startswith("lm_") and port["shape"][-1] == 2048:
                    port["shape"][-1] = 1
        inputs, outputs = (
            {k: (v["dtype"], v["shape"]) for k, v in ports[side].items()}
            for side in ("inputs", "outputs")
        )
        if name == "lm_prelude":
            inputs["conv_in.0"] = outputs["conv_out.0"] = (audio.F, ["batch", 1, 1])
        audio._save_helper(out, name, fn, inputs, outputs)
    generation._write_policy(out, 248077, generation.CODE_COUNT)
    audio.audio_helpers(out, codec_chunk=8, codec_overlap=2)
    generation._publish_variants(
        out,
        package,
        pipeline["additional_workflows"]["render_audio"],
        {"chunk_frames": 8, "chunk_overlap": 2},
        stream_denoise_hops=2,
        stream_startup_hops=2,
    )
    dest.mkdir(parents=True, exist_ok=True)
    for path in out.iterdir():
        if path.suffix == ".onnx":
            model = onnx.load(path)
            for node in model.graph.node:
                del node.metadata_props[:]
            onnx.save(model, dest / (path.name + ".textproto"), format="textproto")
        else:
            data = json.loads(path.read_text().replace('.onnx"', '.onnx.textproto"'))
            text = (
                yaml.safe_dump(
                    data, sort_keys=False, default_flow_style=None, width=110
                )
                if path.suffix == ".yaml"
                else json.dumps(data, indent=2) + "\n"
            )
            (dest / path.name).write_text(text, encoding="utf-8")


def build(dest):
    with (
        tempfile.TemporaryDirectory() as directory,
        export_precision.export_scope(
            "Weight-free Native CPU workflow fixture with FP32 audio ports"
        ),
    ):
        _build(Path(directory), dest)


if __name__ == "__main__":
    build(DEST)
