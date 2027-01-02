"""Opt-in greedy clip translation parity fixture for How2Sign."""

import argparse
import io
import json
import pickletools
import shutil
import zipfile
from pathlib import Path

import export_precision
import onnx
import onnx_ir as ir
import torch
import vocabulary
from torch import nn
from transformers import MBartConfig, MBartForConditionalGeneration

LIMIT = 16


def language_model(path):
    vocabulary.verify(path, vocabulary.SHA256)
    config = MBartConfig(
        vocab_size=3859,
        d_model=1024,
        encoder_layers=3,
        decoder_layers=3,
        encoder_attention_heads=8,
        decoder_attention_heads=8,
        encoder_ffn_dim=4096,
        decoder_ffn_dim=4096,
        activation_function="relu",
        scale_embedding=True,
        tie_word_embeddings=False,
        use_cache=False,
        attn_implementation="eager",
    )
    model = MBartForConditionalGeneration(config).eval()
    with zipfile.ZipFile(path) as archive:
        # Inspect the pinned data-only name/storage associations without
        # deserializing the training arguments or importing upstream code.
        ops = list(pickletools.genops(archive.read("archive/data.pkl")))
        members = {}
        for j, (op, name, _) in enumerate(ops):
            if (
                op.name == "BINUNICODE"
                and name.startswith("mbart.")
                and ops[j + 2][1] == 5
            ):
                key = ops[j + 7][1]
                # Both embed_tokens aliases refer to the shared tensor's memo.
                members[name[6:]] = 135 if key == 1180 else int(key)
        if set(members) != set(model.state_dict()) or set(members.values()) != set(
            range(134, 273)
        ):
            raise ValueError(
                "Checkpoint tensor names differ from the pinned mBART architecture"
            )
        with torch.no_grad():
            for name, spec in model.state_dict().items():
                raw = bytearray(archive.read(f"archive/data/{members[name]}"))
                spec.copy_(torch.frombuffer(raw, dtype=torch.float32).reshape_as(spec))
    return model


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder

    def forward(self, embeddings):
        return self.encoder(inputs_embeds=embeddings, return_dict=False)[0]


class Step(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        self.head = model.lm_head
        self.register_buffer("bias", model.final_logits_bias)

    def forward(self, memory, sequence, index):
        hidden = self.decoder(
            input_ids=sequence,
            encoder_hidden_states=memory,
            use_cache=False,
            return_dict=False,
        )[0]
        row = hidden.index_select(1, index).squeeze(1)
        token = (self.head(row) + self.bias).argmax(-1)
        return torch.where(
            torch.arange(LIMIT + 1) == index + 1, token, sequence
        ), token != 2


def export(module, inputs, outputs, path):
    buffer = io.BytesIO()
    torch.onnx.export(
        module.eval(),
        tuple(inputs.values()),
        buffer,
        input_names=list(inputs),
        output_names=outputs,
        opset_version=18,
        dynamo=False,
        do_constant_folding=False,
    )
    graph = onnx.version_converter.convert_version(
        onnx.load_from_string(buffer.getvalue()), 29
    )
    checked = ir.from_proto(graph)
    sources = module.state_dict()
    for name, value in checked.graph.initializers.items():
        if name in sources:
            if sources[name].dtype != torch.float32:
                raise ValueError(f"Unexpected dtype for {name}")
            export_precision.record_source(value, ir.DataType.FLOAT)
    export_precision.check_model(checked, str(path))
    onnx.checker.check_model(ir.to_proto(checked))
    ir.save(checked, path)


@torch.no_grad()
def stage(args):
    export_precision.require_fp32("How2Sign mBART")
    root = args.root
    words = vocabulary.build(args.checkpoint, args.labels, args.base, root)
    model = language_model(args.checkpoint)
    emb = torch.frombuffer(
        bytearray((root / "expected.f32").read_bytes()), dtype=torch.float32
    ).reshape(1, 3, 1024)
    start = words.index("en_XX")
    expected = model.generate(
        inputs_embeds=emb,
        decoder_start_token_id=start,
        num_beams=1,
        max_new_tokens=LIMIT,
        forced_eos_token_id=None,
        use_cache=False,
    )
    encoder = Encoder(model)
    step = Step(model)
    memory = encoder(emb)
    seed = torch.full((1, LIMIT + 1), start, dtype=torch.long)
    tokens = seed
    for i in range(LIMIT):
        tokens, active = step(memory, tokens, torch.tensor([i]))
        if not active.item():
            break
    if not torch.equal(tokens[:, : i + 2], expected):
        raise ValueError(
            f"Fixed context differs from greedy generation {tokens} vs {expected}"
        )
    if expected[0, -1].item() != model.config.eos_token_id:
        raise ValueError(
            "The reference probe did not reach EOS within its token budget"
        )
    print("Reference IDs", expected.tolist())
    ordinary = words.index("ar_AR")
    sentence = (
        "".join(words[t] for t in expected[0, 1:] if 4 <= t < ordinary)
        .replace("▁", " ")
        .strip()
    )
    if not sentence:
        raise ValueError(
            "No-sign probe unexpectedly produced an empty sentence; review the model and vocabulary"
        )
    print("No-sign false positive detected on synthetic input")
    (root / "tokens.i64").write_bytes(tokens.numpy().tobytes())
    package = root / "translation"
    package.mkdir(exist_ok=True)
    source = root / "workflow"
    shutil.copyfile(source / "frontend.onnx", package / "frontend.onnx")
    export_translation(
        package,
        encoder,
        step,
        emb,
        memory,
        seed,
        json.loads((source / "inference_metadata.json").read_text()),
    )


def export_translation(package, encoder, step, emb, memory, seed, doc):
    start = int(seed[0, 0])
    export(encoder, {"embeddings": emb}, ["memory"], package / "encoder.onnx")
    export(
        step,
        {"memory": memory, "sequence": seed, "index": torch.tensor([0])},
        ["updated", "more"],
        package / "step.onnx",
    )
    path = package / "inference_metadata.json"
    doc["components"].update(
        encoder={"graph": "encoder.onnx"}, step={"graph": "step.onnx"}
    )
    vision = doc["programs"]["encode"]
    doc["programs"]["translate"] = {
        "inputs": vision["inputs"],
        "outputs": {"tokens": {"dtype": "int64", "shape": [1, LIMIT + 1]}},
        "constants": {
            "seed": {"dtype": "int64", "shape": [1, LIMIT + 1], "fill": start},
            "limit": {"dtype": "int64", "shape": [1], "fill": LIMIT},
            "begin": {"dtype": "bool", "shape": [1], "fill": True},
        },
        "body": [
            vision["body"][0],
            {
                "invoke": {
                    "component": "encoder",
                    "inputs": {"embeddings": "features"},
                    "outputs": {"memory": "context"},
                }
            },
            {
                "loop": {
                    "limit": "limit",
                    "while": "active",
                    "index": "index",
                    "carry": {
                        "sequence": {"initial": "seed", "next": "next_tokens"},
                        "active": {"initial": "begin", "next": "again"},
                    },
                    "body": [
                        {
                            "invoke": {
                                "component": "step",
                                "inputs": {
                                    "memory": "context",
                                    "sequence": "sequence",
                                    "index": "index",
                                },
                                "outputs": {"updated": "next_tokens", "more": "again"},
                            }
                        }
                    ],
                }
            },
            {"emit": {"value": "sequence", "output": "tokens"}},
        ],
    }
    path.write_text(json.dumps(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["checkpoint", "labels", "base", "root"]:
        parser.add_argument(name, type=Path)
    export_precision.add_precision_argument(parser)
    args = parser.parse_args()
    with export_precision.export_scope(args.allow_fp32):
        stage(args)
