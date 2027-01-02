"""Reproduce the How2Sign tokenizer trim and verify the retained embedding rows."""

import gzip
import hashlib
import json
import pickletools
import zipfile

import numpy as np
import sentencepiece as spm
from frontend import SHA256
from transformers.models.mbart.tokenization_mbart import FAIRSEQ_LANGUAGE_CODES

VOCABULARY = "5d817ef060051e3059a3a3f5573effcc49154b1dd573d2468bd3b492513fb8e8"
LABELS = "326d5e8001b394886ea285847903c510eab9b62175299abb275d2be0e6632b8c"
PIECES = "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"
BASE = "6e55bd7b105d99e6e25fafd4125cd5acb956ad2daef209b74fc4fb72113dcf84"


def verify(path, digest):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(
                f"Unexpected digest for {path}. Download the documented revision."
            )


def retained(labels, pieces):
    verify(labels, LABELS)
    verify(pieces, PIECES)
    # Extract only string literals. The pinned labels store each text field
    # immediately before its sentence. No object construction or pickle.load.
    with gzip.open(labels) as stream:
        strings = iter(
            value
            for op, value, _ in pickletools.genops(stream)
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE")
        )
        sentences = [next(strings) for field in strings if field == "text"]
    tokenizer = spm.SentencePieceProcessor(model_file=str(pieces))
    selected = sorted({i for sentence in sentences for i in tokenizer.encode(sentence)})
    if len(sentences) != 1602 or len(selected) != 3829 or selected[0] < 3:
        raise ValueError(
            "Unexpected How2Sign label inventory or SentencePiece tokenization"
        )
    # mBART inserts PAD at index 1 and appends 25 languages and MASK.
    words = ["<s>", "<pad>", "</s>", "<unk>"] + [
        tokenizer.id_to_piece(i) for i in selected
    ]
    words += FAIRSEQ_LANGUAGE_CODES + ["<mask>"]
    ids = [0, 1, 2, 3] + [i + 1 for i in selected] + list(range(250001, 250027))
    return words, ids


def normalized(matrix):
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True).clip(min=1e-9)


def build(checkpoint, labels, base, root):
    words, ids = retained(labels, base / "sentencepiece.bpe.model")
    verify(checkpoint, SHA256)
    weights = base / "pytorch_model.bin"
    verify(weights, BASE)
    # Byte offset of model.shared.weight in this exact legacy PyTorch archive.
    original = np.memmap(
        weights, mode="r", dtype="<f4", offset=919709697, shape=(250027, 1024)
    )[ids]
    with zipfile.ZipFile(checkpoint) as archive:
        learned = np.frombuffer(archive.read("archive/data/135"), dtype="<f4").reshape(
            3859, 1024
        )
    scores = normalized(learned) @ normalized(original).T
    minimum = scores.diagonal().min()
    if not np.array_equal(scores.argmax(1), np.arange(len(ids))) or not minimum > 0.85:
        raise ValueError(
            "Embedding rows disagree with the reconstructed mBART vocabulary"
        )
    print(f"Verified {len(words)} input embedding rows, minimum cosine {minimum:.6f}")
    output = root / "vocabulary.json"
    output.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    verify(output, VOCABULARY)
    return words
