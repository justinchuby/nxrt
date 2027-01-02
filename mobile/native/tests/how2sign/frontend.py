"""Pinned How2Sign visual frontend fixture. Never deserialize checkpoint objects."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import export_precision
import onnx
import onnx_ir as ir
import torch
from torch import nn
from torchvision.models import resnet18

SHA256 = "37d2beaf8d54b8289042aea85b54e530700d9bfb645bdd9fa81b29a3a993f9d2"


class Frontend(nn.Module):
    """Test-only reconstruction of the published GFSLT-VLP visual branch."""

    def __init__(self):
        super().__init__()
        self.frame = resnet18(weights=None)
        self.frame.fc = nn.Identity()
        self.temporal = nn.Sequential(
            nn.Conv1d(512, 1024, 5),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(1024, 1024, 5),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.projection = nn.Linear(1024, 1024)
        self.norm = nn.BatchNorm1d(1024)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))

    def forward(self, rgb):
        x = (rgb.float() / 255 - self.mean) / self.std
        features = self.frame(x.permute(0, 3, 1, 2))
        # Inputs are padded to a multiple of four before adding endpoint copies.
        padded = torch.cat(
            [features[:1].repeat(8, 1), features, features[-1:].repeat(8, 1)]
        )
        sequence = self.temporal(padded.T.unsqueeze(0)).transpose(1, 2)
        projected = self.projection(sequence)
        return self.norm(projected.transpose(1, 2)).relu().transpose(1, 2)


def load_checkpoint(path):
    # Storage order is specific to this digest. Read only raw tensor members,
    # excluding data.pkl, optimizer, decoder and training arguments.
    model = Frontend()
    # This ordering was checked against all 141 named storage entries in the
    # pinned archive. Refuse even shape-compatible reorderings by torchvision.
    order = "\n".join(model.state_dict()).encode()
    if (
        hashlib.sha256(order).hexdigest()
        != "0f7161034b6b6a99b33e5cde53a38735f8bb3dd0b5772d993b93ac61b37e7112"
    ):
        raise ValueError(
            "Unexpected parameter order. Use the pinned PyTorch and torchvision versions."
        )

    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(
                "Unexpected How2Sign checkpoint. Download the pinned best_checkpoint.pth."
            )
        with zipfile.ZipFile(stream) as archive:
            for layer, start, count in (
                (model.frame, 0, 120),
                (model.temporal, 120, 14),
                (model.projection, 273, 2),
                (model.norm, 275, 5),
            ):
                weights = {}
                members = range(start, start + count)
                for (name, spec), member in zip(
                    layer.state_dict().items(), members, strict=True
                ):
                    raw = bytearray(archive.read(f"archive/data/{member}"))
                    if len(raw) != spec.numel() * spec.element_size():
                        raise ValueError(
                            f"Storage {member} does not match {name} {spec.shape}"
                        )
                    weights[name] = torch.frombuffer(raw, dtype=spec.dtype).reshape_as(
                        spec
                    )
                layer.load_state_dict(weights, strict=True)
    return model.eval()


def stage(path, root):
    export_precision.require_fp32("How2Sign visual frontend")
    model = load_checkpoint(path)
    root.mkdir(parents=True, exist_ok=True)
    # Reproducible asymmetric moving pattern. No recordings or downloaded clips.
    t, y, x = torch.meshgrid(
        torch.arange(8), torch.arange(128), torch.arange(128), indexing="ij"
    )
    rgb = torch.stack([x + 9 * t, y + 15 * t, (x + y + 21 * t) % 256], dim=-1).byte()
    with torch.no_grad():
        expected = model(rgb)
        if not torch.isfinite(expected).all() or torch.allclose(
            expected, model(rgb.flip(0))
        ):
            raise ValueError("Expected finite, order-sensitive temporal embeddings")
    (root / "frames.rgb").write_bytes(rgb.numpy().tobytes())
    (root / "expected.f32").write_bytes(expected.numpy().tobytes())
    export_frontend(model, rgb, expected, root / "workflow")


def export_frontend(model, rgb, expected, package):
    buf = io.BytesIO()
    torch.onnx.export(
        model,
        (rgb,),
        buf,
        input_names=["rgb"],
        output_names=["embeddings"],
        opset_version=18,
        dynamo=False,
        do_constant_folding=False,
    )
    graph = onnx.version_converter.convert_version(
        onnx.load_from_string(buf.getvalue()), 29
    )
    checked = ir.from_proto(graph)
    source = model.state_dict()
    for name, value in checked.graph.initializers.items():
        if name in source:
            if source[name].dtype != torch.float32:
                raise ValueError(f"Unexpected checkpoint dtype for {name}")
            export_precision.record_source(value, ir.DataType.FLOAT)
    export_precision.check_model(checked, "frontend.onnx")
    graph = ir.to_proto(checked)
    onnx.checker.check_model(graph)
    metadata = {
        "schema_version": "v3",
        "components": {"vision": {"graph": "frontend.onnx"}},
        "programs": {
            "encode": {
                "inputs": {"rgb": {"dtype": "uint8", "shape": list(rgb.shape)}},
                "outputs": {
                    "embeddings": {"dtype": "float32", "shape": list(expected.shape)}
                },
                "body": [
                    {
                        "invoke": {
                            "component": "vision",
                            "inputs": {"rgb": "rgb"},
                            "outputs": {"embeddings": "features"},
                        }
                    },
                    {"emit": {"output": "embeddings", "value": "features"}},
                ],
            }
        },
    }
    package.mkdir(exist_ok=True)
    (package / "inference_metadata.json").write_text(json.dumps(metadata))
    (package / "frontend.onnx").write_bytes(graph.SerializeToString())
    print(f"Expected {tuple(expected.shape)} from {len(graph.graph.node)} ONNX nodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("root", type=Path)
    export_precision.add_precision_argument(parser)
    args = parser.parse_args()
    with export_precision.export_scope(args.allow_fp32):
        stage(args.checkpoint, args.root)
