#!/usr/bin/env python3
"""Give a package's sequence axes the distinct symbols its graphs declare.

Some published packages spell every sequence-like axis `sequence`:

    request.past_key_values.N.key:   [batch, <heads>, sequence, <head_dim>]
    target.present.N.key:            [batch, <heads>, sequence, <head_dim>]
    assistant.shared_kv.<g>.key:     [batch, <heads>, sequence, <head_dim>]
    assistant.attention_mask:        [batch, sequence]
    request.input_ids:               [batch, sequence]

The exported graphs do not. They distinguish, by name:

    target    input_ids               [batch, sequence_len]
    target    past_key_values.N.key   [batch, 1, past_sequence_len, <d>]
    target    present.N.key           [batch, 1, past_sequence_len + sequence_len, <d>]
    assistant inputs_embeds           [batch, q_len, <fused>]
    assistant attention_mask          [batch, kv_len_full_attention]
    assistant shared_kv.full_*        [batch, 1, kv_len_full_attention, <d>]
    assistant shared_kv.sliding_*     [batch, 1, kv_len_sliding_attention, <d>]

Collapsing them costs two distinct, silent failures:

1. A runtime that binds a package's symbols from the tensors it is handed
   rejects any pass whose cache is not exactly as long as its prompt --
   an empty cache binds `sequence` to 0 after `input_ids` bound it to 6.

2. A chained speculative proposal narrows every proposer port that shares the
   fused input's position symbol down to the step's single position. A
   borrowed-KV drafter whose cache axis is *also* called `sequence` therefore
   drafts against one position of the cache instead of all of it -- a proposal
   that is well formed, plausibly tallied, and accepted at a rate of zero.

This edits v3 boundary contracts bound directly to graph calls and emits.
Only the selected scalar spans change, preserving comments and flow style.

Usage:

    python scripts/name_sequence_axes.py <package>/inference_metadata.yaml ...
"""

from __future__ import annotations

import argparse
import pathlib

import yaml


def axes(program):
    """Resolve graph port conventions through v3 value bindings."""
    requests = {}
    results = {}
    for step in program["body"]:
        if "invoke" not in step:
            continue
        call = step["invoke"]
        bindings = call["inputs"]
        for port, value in bindings.items():
            if port.startswith("past_key_values."):
                axis = (2, "past_sequence")
            elif port.startswith("shared_kv.full_attention."):
                axis = (2, "full_kv_sequence")
            elif port.startswith("shared_kv.sliding_attention."):
                axis = (2, "sliding_kv_sequence")
            elif port == "attention_mask" and any(
                key.startswith("shared_kv.full_attention.") for key in bindings
            ):
                axis = (1, "full_kv_sequence")
            else:
                axis = None
            if requests.setdefault(value, axis) != axis:
                raise ValueError(f"conflicting cache axes for {value}")
        for port, value in call["outputs"].items():
            if port.startswith("present."):
                results[value] = (2, "total_sequence")
    yield "inputs", {key: rule for key, rule in requests.items() if rule is not None}
    outputs = {}
    for step in program["body"]:
        if "emit" in step:
            emit = step["emit"]
            if emit["value"] in results:
                outputs[emit["output"]] = results[emit["value"]]
    yield "outputs", outputs


def fields(node):
    return {key.value: value for key, value in node.value}


def rewrite(text: str, old: str) -> tuple[str, int]:
    doc = yaml.safe_load(text)
    if doc.get("schema_version") != "v3":
        raise ValueError("expected schema_version v3")
    # An anchor can share one source span between unrelated contracts.
    if any(token.anchor for token in yaml.parse(text) if hasattr(token, "anchor")):
        raise ValueError("expand YAML anchors before rewriting axes")
    programs = fields(fields(yaml.compose(text))["programs"])
    edits = []
    for name, program in doc["programs"].items():
        nodes = fields(programs[name])
        for direction, rules in axes(program):
            if direction not in nodes:
                continue
            for key, entry in fields(nodes[direction]).items():
                if key not in rules:
                    continue
                index, symbol = rules[key]
                shape = fields(entry).get("shape")
                if not shape or index >= len(shape.value):
                    continue
                dim = shape.value[index]
                if dim.value != old or dim.value == symbol or dim.tag != "tag:yaml.org,2002:str":
                    continue
                start, end = dim.start_mark.index, dim.end_mark.index
                quote = dim.style or ""
                if text[start:end] != quote + old + quote:
                    raise ValueError(f"unsupported spelling of {name}.{key} axis {index}")
                edits.append((start, end, quote + symbol + quote))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text, len(edits)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=pathlib.Path, nargs="+")
    parser.add_argument("--from-symbol", default="sequence")
    args = parser.parse_args()

    for path in args.metadata:
        text = path.read_text(encoding="utf-8")
        rewritten, changed = rewrite(text, args.from_symbol)
        if changed == 0:
            print(f"{path}: no sequence axis declared '{args.from_symbol}'; unchanged")
            continue
        path.write_text(rewritten, encoding="utf-8")
        print(f"{path}: {changed} axes renamed off '{args.from_symbol}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
