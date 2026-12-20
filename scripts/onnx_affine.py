"""Portable opset-29 affine projections over unmodified packed SafeTensors."""

from dataclasses import dataclass

import onnx_ir as ir
import torch
from onnx_ir import tensor_adapters

if __package__:
    from .onnx_projections import lower_affine_matrix
    from . import export_precision, safetensor_export
else:
    from onnx_projections import lower_affine_matrix
    import export_precision
    import safetensor_export


@dataclass(frozen=True)
class AffineMatrix:
    words: torch.Tensor
    scales: torch.Tensor
    offsets: torch.Tensor
    bits: int
    group_size: int

    def __post_init__(self):
        if (type(self.bits) is not int or self.bits not in (2, 4, 8) or type(self.group_size) is not int
                or self.group_size <= 0 or self.group_size * self.bits % 32):
            raise ValueError("Use 2, 4 or 8 bits and a positive group size occupying whole UINT32 words")
        if (self.words.dtype != torch.uint32 or self.words.ndim != 2
                or self.scales.ndim != 2 or self.scales.shape != self.offsets.shape
                or self.scales.dtype not in (torch.bfloat16, torch.float16)
                or self.offsets.dtype != self.scales.dtype or not self.words.numel()
                or self.words.shape != (self.scales.shape[0], self.shape[1] * self.bits // 32)):
            raise ValueError("Expected UINT32 [N,K*bits/32] and matching half scales and offsets [N,K/group_size]")

    @property
    def shape(self):
        return (self.scales.shape[0], self.scales.shape[1] * self.group_size)

    @property
    def dtype(self):
        return self.scales.dtype

    def __getitem__(self, rows: slice):
        if not isinstance(rows, slice) or rows.step not in (1, None):
            raise ValueError("Use a contiguous row interval for an affine matrix")
        return AffineMatrix(self.words[rows], self.scales[rows], self.offsets[rows], self.bits, self.group_size)

    def logical_tensor(self, name):
        # Shape only. Mobius constructs the ordinary Linear and embedding
        # topology first. No unpacked payload exists to serialize.
        return tensor_adapters.TorchTensor(torch.empty(self.shape, dtype=self.dtype, device="meta"), name=name)

    def lower(self, graph, value):
        name = value.name
        n, groups = self.scales.shape
        parts = []
        for label, source in (("words", self.words), ("scales", self.scales), ("offsets", self.offsets)):
            key = f"{name}.{label}"
            external = safetensor_export.external_tensor(key, source.view(n, groups, -1))
            part = ir.val(key, const_value=external)
            export_precision.record_source(part, external.dtype)
            graph.register_initializer(part)
            parts.append(part)
        lower_affine_matrix(graph, value, parts, self.bits, self.group_size)


def lower_affine_matrices(graph):
    for value in list(graph.initializers.values()):
        if (matrix := value.meta.get("affine_matrix")) is not None:
            matrix.lower(graph, value)
