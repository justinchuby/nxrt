"""Repack an ONNX model's external data so only referenced bytes are stored.

Streams byte ranges from the old blob to the new one and rewrites offsets in
the (small) model proto. Never loads tensor data into memory, so it works on
blobs far larger than RAM.

Why this exists
---------------
`onnx.external_data_helper.save_external_data` opens the target with ``"r+b"``
and immediately seeks to the end, so it **appends**. An exporter that saves
twice into the same directory — an fp16 pass followed by a quantization pass, a
retry, a re-run over an existing output — silently doubles the blob and leaves
the first generation referenced by nothing. The model still loads and still
produces correct output, which is why it goes unnoticed.

`models/qwen14b-zp` was affected: 16.652 GB on disk, of which a contiguous
8.323 GB prefix (50.02%) was unreferenced. That cost 2x disk, 2x download, and
2x pinned host RAM under the memory-mapped weight path, which registers the
whole mapping (`host_registered_bytes = 16,652,453,888` for 8.33 GB of live
weights). It also produced a wrong number: sizing weight budgets from file size
rather than referenced extents made the model look 2.00x larger than it is
(#853, fixed in #856). Reported upstream as onnxruntime/mobius#488.

Verify the result, do not assume it: a repacked model must produce byte-identical
token IDs to the original on the same prompt and binary.

Use a dedicated directory with all graphs and assets. The destination must be
new and outside that directory. Metadata and auxiliary files are copied verbatim.

Usage: python scripts/repack_external_data.py SRC_DIR DST_DIR
"""

import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path, PureWindowsPath

import onnx
from google.protobuf.message import DecodeError

ALIGN = 4096
COPY_CHUNK = 32 << 20
FORMATS = {".onnx": "protobuf", ".onnx.json": "json", ".onnx.textproto": "textproto"}


def external_tensors(message):
    """Visit initializers, sparse values, graph attributes and function bodies."""
    if isinstance(message, onnx.TensorProto):
        if message.data_location == onnx.TensorProto.EXTERNAL:
            yield message
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in value if field.is_repeated else (value,):
                yield from external_tensors(child)


def span(graph, tensor, files):
    fields = {kv.key: kv.value for kv in tensor.external_data}
    where = f"{graph} tensor {tensor.name!r}"
    if len(fields) != len(tensor.external_data):
        raise ValueError(f"{where}: remove duplicate external_data keys")
    extra = set(fields) - {"location", "offset", "length"}
    if extra:
        raise ValueError(
            f"{where}: cannot safely relocate external_data {sorted(extra)}, "
            "export plain location, offset and length entries"
        )
    location = fields.get("location", "")
    if (
        not location
        or "\\" in location
        or PureWindowsPath(location).drive
        or any(part in {"", ".", ".."} for part in location.split("/"))
    ):
        raise ValueError(
            f"{where}: use a portable relative location instead of {location!r}"
        )
    blob = graph.parent / location
    if blob not in files:
        raise ValueError(f"{where}: supply the referenced regular file {blob}")
    size = files[blob].stat().st_size
    try:
        offset = int(fields.get("offset", 0))
        length = int(fields.get("length", size - offset))
    except ValueError as exc:
        raise ValueError(f"{where}: use integer offset and length for {blob}") from exc
    if not 0 <= offset <= offset + length <= size:
        raise ValueError(
            f"{where}: range {offset}+{length} exceeds {blob} ({size} bytes), "
            "check the external_data offset and length"
        )
    return blob, (offset, length)


def compact(source, destination, ranges):
    """Write each distinct range once, even when several graphs share it."""
    with source.open("rb") as reader, destination.open("xb") as writer:
        for (offset, length), tensors in sorted(ranges.items()):
            writer.write(b"\0" * (-writer.tell() % ALIGN))
            start = writer.tell()
            reader.seek(offset)
            remaining = length
            while remaining:
                chunk = reader.read(min(COPY_CHUNK, remaining))
                if not chunk:
                    raise ValueError(
                        f"{source} changed during repack, retry on a stable tree"
                    )
                writer.write(chunk)
                remaining -= len(chunk)
            for tensor in tensors:
                fields = {kv.key: kv for kv in tensor.external_data}
                for key, value in (("offset", start), ("length", length)):
                    entry = (
                        fields[key]
                        if key in fields
                        else tensor.external_data.add(key=key)
                    )
                    entry.value = str(value)
        return writer.tell()


def repack(source, destination):
    """Repack a dedicated regular directory without rewriting declarations."""
    if not source.is_dir() or source.is_symlink():
        raise ValueError(f"{source}: choose a regular model directory")
    source = source.resolve()
    if (
        destination.exists()
        or destination.is_symlink()
        or destination.resolve().is_relative_to(source)
    ):
        raise ValueError(f"{destination}: choose a new directory outside {source}")

    files = {}
    pending = [source]
    while pending:
        for path in pending.pop().iterdir():
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError(
                    f"{path}: materialize links and special files before repacking"
                )
            if path.is_file():
                files[path.relative_to(source)] = path
            else:
                pending.append(path)

    models = {}
    graphs = set()
    blobs = defaultdict(lambda: defaultdict(list))
    for name, path in files.items():
        fmt = next((v for k, v in FORMATS.items() if name.name.endswith(k)), None)
        if fmt is None:
            continue
        try:
            graphs.add(name)
            model = onnx.load(path, format=fmt, load_external_data=False)
        except (ValueError, DecodeError) as exc:
            raise ValueError(f"{path}: check the ONNX {fmt} encoding, {exc}") from exc
        for tensor in external_tensors(model):
            blob, extent = span(name, tensor, files)
            blobs[blob][extent].append(tensor)
            models[name] = (model, fmt)
    if not blobs:
        raise ValueError(f"{source}: supply ONNX graphs with external tensor data")
    if blobs.keys() & graphs:
        raise ValueError("use separate files for graphs and external weights")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "package"
        for name in files:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
        for name, ranges in blobs.items():
            size = compact(files[name], stage / name, ranges)
            print(f"{name}: {files[name].stat().st_size:,} -> {size:,} bytes")
        for name, path in files.items():
            if name in models:
                model, fmt = models[name]
                data = onnx.serialization.registry.get(fmt).serialize_proto(model)
                (stage / name).write_bytes(data)
            elif name not in blobs:
                shutil.copy2(path, stage / name)
        stage.rename(destination)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(f"usage: python {sys.argv[0]} SRC_DIR DST_DIR")
    try:
        repack(Path(sys.argv[1]), Path(sys.argv[2]))
    except (OSError, ValueError) as exc:
        sys.exit(f"cannot repack {sys.argv[1]} into {sys.argv[2]}: {exc}")
