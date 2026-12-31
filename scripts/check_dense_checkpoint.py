"""Exercise public Engine GGUF loading on two small dense decoder fixtures.

Run under tq with a release native_checkpoint_probe. Every plugin is optional.
The committed fixtures lack tokenizers. Insert a metadata-only vocabulary into
temporary copies and submit explicit IDs. This does not test tokenization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from compare_checkpoint_logits import compare_row, native_receipt, read_f32

FIXTURES = Path(__file__).resolve().parents[1] / "crates/onnx-gguf-importer/tests/fixtures"
MODELS = ("qwen3_per_head_rms_f32", "gemma_effective_norm_f32")


def prepared_copy(path):
    """Bind the seven-token test vocabulary without touching tensor offsets."""
    raw = (FIXTURES / path.name).read_bytes()
    reference = json.loads((FIXTURES / (path.stem + "_golden.json")).read_bytes())
    if hashlib.sha256(raw).hexdigest() != reference["source_sha256"]:
        raise ValueError(f"{path.name} differs from its independent reference")
    magic, version, _, count = struct.unpack_from("<4sIQQ", raw)
    if magic != b"GGUF" or version != 3 or b"tokenizer.ggml." in raw or b"general.alignment" in raw:
        raise ValueError("expected the pinned vocabulary-free GGUF v3 with default alignment")

    def string(value):
        return struct.pack("<Q", len(value)) + value

    def field(key, kind, value):
        return string(key.encode()) + struct.pack("<I", kind) + value

    def array(key, kind, items):
        return field("tokenizer.ggml." + key, 9, struct.pack("<IQ", kind, len(items)) + b"".join(items))

    tokens = [b"[UNK]", b"[CLS]", b"[SEP]", b"[PAD]", b"b", b"c", b"d"]
    fields = [
        field("tokenizer.ggml.model", 8, string(b"bert")),
        array("tokens", 8, [string(token) for token in tokens]),
        array("token_type", 5, [struct.pack("<i", n) for n in (2, 3, 3, 3, 1, 1, 1)]),
    ]
    # GGUF spells the separator key with an 'e'.
    for key, index in (("unknown", 0), ("bos", 1), ("eos", 2), ("padding", 3), ("seperator", 2)):
        fields.append(field(f"tokenizer.ggml.{key}_token_id", 4, struct.pack("<I", index)))
    padding = field("fixture.padding", 8, string(b""))
    extra = -(sum(map(len, fields)) + len(padding)) % 32
    fields.append(field("fixture.padding", 8, string(b"x" * extra)))
    # Preserve the original metadata, tensor table, padding and payload verbatim.
    with path.open("xb") as output:
        output.write(raw[:16] + struct.pack("<Q", count + len(fields)) + b"".join(fields))
        output.write(raw[24:])
    return reference


def run(probe, model, prefix, ids, plugin):
    cmd = [probe, "--kv-storage", "float32", "--packed-activation-arithmetic", "float32"]
    if plugin:
        cmd.extend(["--plugin", *plugin])
    cmd.extend([model, prefix, "1073741824", "16", *map(str, ids)])
    stdout = prefix.with_suffix(".stdout")
    with stdout.open("xb") as output:
        subprocess.run(cmd, check=True, stdout=output)
    receipt, _ = native_receipt(stdout)
    plan = json.loads(prefix.with_suffix(".plan.json").read_bytes())
    name = plugin[1] if plugin else None
    partitions = plan["plugin_partitions"]
    if (receipt["requested_plugin"] != name or receipt["compiled_plugin_partitions"] != len(partitions)
            or bool(partitions) != bool(plugin) or any(not part["nodes"] for part in partitions)):
        raise ValueError(f"{name}: missing or inconsistent compiled placement")
    if (receipt["consumed_ids"] != [ids, [ids[-1]]] or receipt["logits_widths"] != [7, 7]
            or receipt["queried_logit_positions"] != [len(ids) - 1, len(ids)]
            or receipt["gguf_packed_activation_preference"] != "float32"
            or receipt["gguf_kv_storage"] != "float32"):
        raise ValueError(f"{name}: unexpected history, geometry or arithmetic")
    rows = [read_f32(prefix.with_suffix(f".step{i}.f32"), 7)[0] for i in range(2)]
    return rows, len(partitions)


def error(expected, actual):
    result = compare_row(expected, actual, 2e-4, 2e-4)
    if result["failed_values"] or result["reference_argmax"] != result["candidate_argmax"]:
        raise ValueError(f"decoder output mismatch: {result}")
    return result["maximum_absolute_error"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--plugin", nargs=3, action="append", default=[],
                        metavar=("LIBRARY", "PROVIDER", "RESOURCES"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name in MODELS:
            model = root / (name + ".gguf")
            reference = prepared_copy(model)
            ids = []
            for i, (chunk, step) in enumerate(zip(reference["chunks"], reference["steps"], strict=True)):
                ids.extend(chunk)
                expected = step["logits"]["values"][-7:]
                cpu, _ = run(args.probe, model, root / f"{name}-{i}-cpu", ids, None)
                cpu_error = error(expected, cpu[0])
                print(json.dumps(dict(model=name, ids=ids, provider="cpu", prefill_error=cpu_error)))
                for j, plugin in enumerate(args.plugin):
                    rows, count = run(args.probe, model, root / f"{name}-{i}-{j}", ids, plugin)
                    # The second call repeats the last prompt ID. Use the CPU
                    # continuation, since the golden file consumes a different ID.
                    print(json.dumps(dict(model=name, ids=ids, provider=plugin[1], partitions=count,
                                          prefill_error=error(expected, rows[0]),
                                          decode_cpu_error=error(cpu[1], rows[1]))))


if __name__ == "__main__":
    main()
