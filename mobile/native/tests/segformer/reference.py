"""Create an independent PyTorch reference from the original SafeTensors."""

import sys
from io import BytesIO
from pathlib import Path

import torch
from package import verified
from PIL import Image
from transformers import SegformerForSemanticSegmentation


@torch.inference_mode()
def reference(root: Path):
    source = root / "reference"
    verified(
        source / "config.json",
        "209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
    )
    verified(
        source / "model.safetensors",
        "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
    )
    photo = verified(
        source / "ADE_val_00000001.jpg",
        "99f7af15a7bd66f3d2ad8b98f1b41941c27407a35d303f9b70724cb231a36098",
    )
    model = SegformerForSemanticSegmentation.from_pretrained(
        source, local_files_only=True, use_safetensors=True
    ).eval()
    image = Image.open(BytesIO(photo)).convert("RGB").resize((192, 128))
    # The mobile decoders must undo this storage rotation before inference.
    orientation = Image.Exif()
    orientation[274] = 6
    image.transpose(Image.Transpose.ROTATE_90).save(
        root / "rotated.png", exif=orientation
    )
    rgb = bytearray(image.tobytes())
    pixels = (
        torch.frombuffer(rgb, dtype=torch.uint8)
        .reshape(1, 128, 192, 3)
        .permute(0, 3, 1, 2)
        .float()
    )
    resize = torch.nn.functional.interpolate
    pixels = resize(pixels, (512, 512), mode="bilinear", align_corners=False) / 255
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    logits = model((pixels - mean) / std).logits
    ids = resize(logits, (128, 192), mode="bilinear", align_corners=False).argmax(1)
    (root / "source.rgb").write_bytes(rgb)
    (root / "reference.u8").write_bytes(ids.byte().numpy().tobytes())
    print(
        [
            (model.config.id2label[int(i)], int(count))
            for i, count in zip(*ids.unique(return_counts=True))
        ]
    )


if __name__ == "__main__":
    reference(Path(sys.argv[1]))
