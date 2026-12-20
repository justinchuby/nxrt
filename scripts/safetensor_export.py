"""Build portable ONNX tensor references to unmodified SafeTensors files."""

import ctypes
import errno
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx_ir as ir
import torch
from onnx_ir import tensor_adapters
from safetensors import safe_open

if __package__:
    from . import export_precision
else:
    import export_precision


def _clone(source, destination):
    if sys.platform != "darwin":
        return False
    clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    clonefile.restype = ctypes.c_int
    if clonefile(os.fsencode(source), os.fsencode(destination), 0) == 0:
        return True
    code = ctypes.get_errno()
    if code in (errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
        return False
    raise OSError(code, os.strerror(code), str(source), None, str(destination))


def stage_file(source: Path, destination: Path):
    """Clone locally on APFS. A portable copy never aliases a mutable cache inode."""
    source = source.resolve(strict=True)
    if not destination.is_symlink() and source == destination.resolve():
        return "in place"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        cloned = _clone(source, staged)
        if not cloned:
            shutil.copyfile(source, staged)
        os.replace(staged, destination)
    return "clonefile" if cloned else "copy"


@dataclass(frozen=True)
class _Storage:
    path: Path
    offset: int
    length: int
    dtype: torch.dtype


def map_safetensors(path: Path, *, destination: Path | None = None):
    """Use shape-only tensors. Slices, reshapes and permutations share storage metadata."""
    target = destination if destination is not None else path
    if target.suffix != ".safetensors":
        raise ValueError(f"{target}: use a package-local .safetensors filename")
    # Validate ranges, shapes and lengths with the reference parser before
    # interpreting payload-relative offsets. Never materialize checkpoint data.
    with safe_open(str(path), framework="pt"):
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    dtypes = {
        "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
        "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
        "U32": torch.uint32, "U8": torch.uint8, "BOOL": torch.bool,
    }
    tensors = {}
    for name, entry in header.items():
        dtype = dtypes.get(entry["dtype"])
        if dtype is None:
            raise ValueError(f"{path} weight {name}: unsupported {entry['dtype']}. Add native support before export.")
        if dtype == torch.float32:
            export_precision.require_fp32(f"{path} weight {name!r}")
        start, end = entry["data_offsets"]
        value = torch.empty(entry["shape"], dtype=dtype, device="meta")
        value.untyped_storage().checkpoint = _Storage(target, 8 + length + start, end - start, dtype)
        tensors[name] = value
    if destination is not None:
        method = stage_file(path, target)
        print(f"  {target} ({method})")
    return tensors


def external_tensor(name, source):
    storage = getattr(source.untyped_storage(), "checkpoint", None)
    if storage is None or source.dtype != storage.dtype or not source.is_contiguous():
        raise ValueError(
            f"{name}: expected a contiguous checkpoint view with its original dtype. "
            "Express permutations or other transformations as ONNX operations."
        )
    start = source.storage_offset() * source.element_size()
    length = source.numel() * source.element_size()
    if start < 0 or start + length > storage.length:
        raise ValueError(f"{name} exceeds {storage.path} tensor range. Check the slice and shape.")
    return ir.ExternalTensor(
        storage.path.name, offset=storage.offset + start, length=length,
        dtype=tensor_adapters.from_torch_dtype(storage.dtype),
        shape=ir.Shape(list(source.shape)), name=name, base_dir=storage.path.parent,
    )


def share_identical_view(source, candidate):
    """Reuse a package-local checkpoint range only after a bitwise comparison."""
    if (source.dtype != candidate.dtype or source.shape != candidate.shape
            or not source.is_contiguous() or not candidate.is_contiguous() or not source.numel()):
        return source

    def mapped(value):
        # external_tensor checks offsets and bounds, including sliced views.
        view = external_tensor("shared weight", value)
        path = value.untyped_storage().checkpoint.path
        return np.memmap(path, dtype=np.uint8, mode="r", offset=view.offset, shape=(view.length,))

    left, right = mapped(source), mapped(candidate)
    # Bound temporary comparison storage independently of the embedding size.
    chunk = 1 << 20
    for start in range(0, len(left), chunk):
        if not np.array_equal(left[start:start + chunk], right[start:start + chunk]):
            return source
    return candidate


def contiguous_view(source):
    """Recover file axis order and the ONNX permutation to restore logical order."""
    if source.is_contiguous():
        return source, None
    axes = sorted(range(source.ndim), key=source.stride, reverse=True)
    return source.permute(axes), [axes.index(i) for i in range(source.ndim)]
