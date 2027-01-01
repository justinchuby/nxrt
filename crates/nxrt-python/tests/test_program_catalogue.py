"""Exercise direct catalogue programs with small matching graphs."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import nxrt
import pytest
from google.protobuf import text_format
from onnx import ModelProto, TensorProto, helper
from onnx.reference import ReferenceEvaluator

CATALOGUE = Path(__file__).resolve().parents[3] / "examples/inference_metadata/v3"


def test_indexed_scatter(tmp_path):
    """Ordinary graph indices carry no scheduler authority."""
    i, f = TensorProto.INT64, TensorProto.FLOAT16
    port = helper.make_tensor_value_info
    cache = ["batch", "heads", "capacity", "head_dim"]
    nodes = [
        helper.make_node("Unsqueeze", ["write_indices", "axes"], ["indices"]),
        helper.make_node("Unsqueeze", ["input_ids", "expand"], ["ids"]),
        helper.make_node("Cast", ["ids"], ["values"], to=f),
        helper.make_node(
            "ScatterElements",
            ["past_cache", "indices", "values"],
            ["present_cache"],
            axis=2,
        ),
        helper.make_node("Squeeze", ["values", "squeeze"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "write_one",
        [
            port("input_ids", i, ["batch", 1]),
            port("past_cache", f, cache),
            port("write_indices", i, ["batch"]),
            port("cache_lengths", i, ["batch"]),
        ],
        [
            port("logits", f, ["batch", "sequence", "vocab"]),
            port("present_cache", f, cache),
        ],
        [
            helper.make_tensor("axes", i, [3], [1, 2, 3]),
            helper.make_tensor("expand", i, [2], [2, 3]),
            helper.make_tensor("squeeze", i, [1], [1]),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )
    path = tmp_path / "scatter.nxrtpackage"
    with ZipFile(path, "w") as z:
        z.write(CATALOGUE / "18-static-cache-indexed-scatter.yaml", "inference_metadata.yaml")
        z.writestr("static_cache/decoder.onnx.textproto", text_format.MessageToString(model))
    run = nxrt.load(path, program="main")
    initial = np.arange(8, dtype=np.float16).reshape(2, 1, 4, 1)
    original = initial.copy()
    for indices, ids in [([1, 2], [8, 9]), ([2, 3], [10, 11])]:
        before = initial.copy()
        feeds = {
            "request.input_ids": np.array(ids, np.int64)[:, None],
            "request.cache": initial,
            "request.write_indices": np.array(indices, np.int64),
            "request.cache_lengths": np.array(indices, np.int64),
        }
        result = run.run(feeds)
        for row in range(2):
            single = run.run({k: v[row : row + 1] for k, v in feeds.items()})
            for key in ("next_cache", "logits"):
                np.testing.assert_array_equal(single[key][0], result[key][row])
        np.testing.assert_array_equal(initial, before)
        original[[0, 1], 0, indices, 0] = ids
        np.testing.assert_array_equal(result["next_cache"], original)
        np.testing.assert_array_equal(result["logits"].reshape(-1), ids)
        initial = result["next_cache"]


def test_guided_image_and_latent(tmp_path):
    fixture = CATALOGUE.parents[2] / "tests/fixtures/comfyui_workflows/txt2img_sd15"
    ref = json.loads((fixture / "reference.json").read_text())
    path = tmp_path / "guided.nxrtpackage"
    with ZipFile(path, "w") as z:
        z.write(next(CATALOGUE.glob("28-*.yaml")), "inference_metadata.yaml")
        for f in fixture.rglob("*.onnx.textproto"):
            z.write(f, f.relative_to(fixture))
    run = nxrt.load(path, program="main")
    inputs = {
        "request.input_ids": np.asarray([ref["prompt_tokens"]], np.int64),
        "request.negative_input_ids": np.asarray([ref["negative_tokens"]], np.int64),
    }
    for _ in range(2):
        result = run.run(inputs)
        for name in ("image", "latent"):
            expected = np.asarray(ref[name]).reshape(ref[name + "_shape"])
            np.testing.assert_allclose(result[name], expected, rtol=0, atol=ref["tolerance"])


@pytest.mark.parametrize(
    ("entry", "source"),
    [
        ("starlingFeatures", "starling_features"),
        ("nanoFeatures", "cohere_features"),
        ("nemoFeatures", "nemo_features"),
        ("normalize", "mobilenet_input"),
    ],
)
def test_frontend(tmp_path, entry, source):
    path = tmp_path / "frontend.nxrtpackage"
    graph = CATALOGUE.parents[2] / f"mobile/catalog/{source}.onnx.textproto"
    with ZipFile(path, "w") as z:
        z.write(CATALOGUE / "mobile" / f"{entry}.yaml", "inference_metadata.yaml")
        z.write(graph, "model.onnx.textproto")
    run = nxrt.load(path, program="main")
    oracle = ReferenceEvaluator(text_format.Parse(graph.read_text(), ModelProto()))
    if entry == "normalize":
        cases = [{"rgb": np.arange(224 * 224 * 3, dtype=np.uint8).reshape(1, 224, 224, 3)}]
    else:
        pcm = (0.1 * np.sin(np.arange(12560) * 0.05)).astype(np.float32)
        if entry == "starlingFeatures":
            cases = [{"pcm": pcm[i : i + 7440]} for i in (0, 5120)]
        else:
            cases = [{"pcm": pcm[None, :n]} for n in (8000, 12560)]
    for feeds in cases:
        actual = run.run(feeds)
        expected = oracle.run(None, feeds)
        assert actual.keys() == set(oracle.output_names)
        for key, target in zip(oracle.output_names, expected, strict=True):
            assert actual[key].dtype == target.dtype
            assert np.isfinite(actual[key]).all()
            np.testing.assert_allclose(actual[key], target, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "stage,logical,physical,shape,output,port",
    [
        ("mnist", "image", "Input3", (1, 1, 28, 28), "scores", "Plus214_Output_0"),
        ("mobilenet", "input", "input", (1, 3, 224, 224), "output", "output"),
        ("kolam", "noise", "z", (1, 100), "picture", "picture"),
        ("nemo", "audio_signal", "audio_signal", (1, 80, 96), "logprobs", "logprobs"),
    ],
)
def test_pinned_program(tmp_path, stage, logical, physical, shape, output, port):
    """Check shipped JSON against the same bare graph with physical ports."""
    root = os.getenv("NXRT_CATALOG_ROOT")
    if not root:
        pytest.skip("Set NXRT_CATALOG_ROOT to the offline mobile catalogue")
    catalog = CATALOGUE.parents[2] / "mobile/catalog"
    pin = json.loads((catalog / f"{stage}.json").read_text())
    (graph,) = (Path(root) / stage).glob("*.onnx")
    assert graph.stat().st_size == pin["bytes"]
    assert hashlib.sha256(graph.read_bytes()).hexdigest() == pin["sha256"]
    package = tmp_path / f"{stage}.nxrtpackage"
    with ZipFile(package, "w") as archive:
        document = catalog / "workflows" / stage / "inference_metadata.json"
        archive.write(document, "inference_metadata.json")
        archive.write(graph, "model.onnx")
    direct = nxrt.load(graph)
    prepared = nxrt.load(package, program="main")
    rng = np.random.default_rng(7007)
    for value in (np.zeros(shape, np.float32), rng.standard_normal(shape, dtype=np.float32)):
        extra = {"length": np.array([shape[-1]], np.int64)} if stage == "nemo" else {}
        (expected,) = direct.run([port], {physical: value, **extra})
        result = prepared.run({logical: value, **extra})
        assert set(result) == {output}
        assert result[output].dtype == expected.dtype
        assert np.isfinite(result[output]).all()
        np.testing.assert_allclose(result[output], expected, rtol=1e-5, atol=1e-5)


def verify_pin(path, pin):
    assert path.stat().st_size == pin["bytes"]
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == pin["sha256"]


@pytest.mark.parametrize(
    "stage,size,key,physical,output,port",
    [
        ("mobilenet", 224, "rgb", "input", "output", "output"),
        ("u2netp", 320, "canvas", "input.1", "mask", "1959"),
    ],
)
def test_pinned_rgb_pipeline(tmp_path, stage, size, key, physical, output, port):
    """Check both invocations against NumPy normalization and the pinned bare graph."""
    root = os.getenv("NXRT_CATALOG_ROOT")
    if not root:
        pytest.skip("Set NXRT_CATALOG_ROOT to the offline mobile catalogue")
    catalog = CATALOGUE.parents[2] / "mobile/catalog"
    pin = json.loads((catalog / f"{stage}.json").read_text())
    graph = Path(root) / stage / pin["filename"]
    verify_pin(graph, pin)
    directory = catalog / "workflows" / stage
    classification = stage == "mobilenet"
    package = tmp_path / f"{stage}.nxrtpackage"
    with ZipFile(package, "w") as archive:
        archive.write(graph, "model.onnx")
        if classification:
            archive.write(directory / "rgb.json", "inference_metadata.json")
            archive.write(catalog / "mobilenet_input.onnx.textproto", "input.onnx.textproto")
            archive.write(catalog / "synset.txt", "synset.txt")
        else:
            for name in ("inference_metadata.json", "input.onnx.textproto"):
                archive.write(directory / name, name)
    direct = nxrt.load(graph)
    prepared = nxrt.load(package, program="main")
    shape = (1, size, size, 3)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    rng = np.random.default_rng(7007)
    for rgb in (np.zeros(shape, np.uint8), rng.integers(0, 128, shape, dtype=np.uint8)):
        scale = 255 if classification else max(1, int(rgb.max()))
        normalized = (rgb.astype(np.float32) / np.float32(scale) - mean) / std
        pixels = normalized.transpose(0, 3, 1, 2).copy()
        (expected,) = direct.run([port], {physical: pixels})
        actual = prepared.run({key: rgb})
        assert set(actual) == {output}
        assert np.isfinite(actual[output]).all()
        np.testing.assert_allclose(actual[output], expected, rtol=1e-5, atol=1e-5)


def speech_stage(tmp_path, stage, group, index):
    """Bind a pinned graph and its external data under the standalone program."""
    root = os.getenv("NXRT_CATALOG_ROOT")
    if not root:
        pytest.skip("Set NXRT_CATALOG_ROOT to the offline mobile catalogue")
    catalog = CATALOGUE.parents[2] / "mobile/catalog"
    pins = [json.loads(p) for p in json.loads((catalog / f"{group}.json").read_text())]
    source = Path(root) / stage
    package = tmp_path / stage
    package.mkdir()
    (package / "inference_metadata.yaml").write_bytes(
        (CATALOGUE / "mobile" / f"{stage}.yaml").read_bytes()
    )
    graph = source / Path(pins[index]["filename"]).name
    for pin in pins[index : index + (2 if group == "cohere" else 1)]:
        member = source / Path(pin["filename"]).name
        verify_pin(member, pin)
        shutil.copyfile(member, package / ("model.onnx" if member == graph else member.name))
    return nxrt.load(graph), nxrt.load(package, program="main")


def compare_turn(models, feeds, state=((), ()), inputs=(), outputs=(), *, program_feeds=None):
    """Keep physical and logical successors separate between calls."""
    direct, program = models
    physical, logical = state
    physical_feeds = dict(zip(inputs, physical, strict=True))
    logical_feeds = {f"cache{i}": v for i, v in enumerate(logical)}
    names = [port.name for port in direct.get_outputs()]
    reference = dict(zip(names, direct.run(names, {**feeds, **physical_feeds}), strict=True))
    actual = program.run({**(feeds if program_feeds is None else program_feeds), **logical_feeds})
    mapping = {name: name for name in reference if name not in outputs}
    mapping.update({f"cache{i}": name for i, name in enumerate(outputs)})
    assert actual.keys() == mapping.keys()
    for name, port in mapping.items():
        assert actual[name].dtype == reference[port].dtype
        assert np.isfinite(actual[name]).all()
        np.testing.assert_allclose(actual[name], reference[port], rtol=1e-5, atol=1e-5, err_msg=name)
    successors = ([reference[k] for k in outputs], [actual[f"cache{i}"] for i in range(len(outputs))])
    return actual, successors


def transducer_peers():
    root = os.getenv("NXRT_TRANSDUCER")
    if not root:
        pytest.skip("Set NXRT_TRANSDUCER to the staged transducer package")
    root = Path(root)
    catalog = CATALOGUE.parents[2] / "mobile/catalog"
    pins = [json.loads(p) for p in json.loads((catalog / "starling.json").read_text())]
    for name, pin in zip(("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"), pins[:4], strict=True):
        path = root / name
        verify_pin(path, pin)
    assert (root / "features.onnx.textproto").read_bytes() == (catalog / "starling_features.onnx.textproto").read_bytes()
    assert json.loads((root / "inference_metadata.json").read_text()) == json.loads(
        (catalog / "workflows/starlingEncoder/transducer.json").read_text()
    )
    return [(nxrt.load(root / graph), nxrt.load(root, program=entry))
            for graph, entry in (("encoder.onnx", "encode"), ("decoder.onnx", "predict"), ("joiner.onnx", "join"))]


@pytest.mark.parametrize("combined", [False, True], ids=["standalone", "transducer"])
def test_starling_stages(tmp_path, combined):
    if combined:
        encoder, predictor, joiner = transducer_peers()
        frontend = nxrt.load(CATALOGUE.parents[2] / "mobile/catalog/starling_features.onnx.textproto")
        pcm = np.random.default_rng(7007).uniform(-1, 1, 12560).astype(np.float32)
    else:
        encoder = speech_stage(tmp_path, "starlingEncoder", "starling", 0)
        predictor = speech_stage(tmp_path, "starlingDecoder", "starling", 1)
        joiner = speech_stage(tmp_path, "starlingJoiner", "starling", 2)
    ports = [p for p in encoder[0].get_inputs() if p.name != "x"]
    assert len(ports) == 116
    batch = next(port for port in encoder[0].get_inputs() if port.name == "x").shape[0]
    initial = [
        np.zeros([1 if dim == batch else dim for dim in port.shape],
                 np.int64 if port.name == "processed_lens" else np.float32)
        for port in ports
    ]
    state = (initial, initial)
    inputs = [p.name for p in ports]
    outputs = ["new_" + name for name in inputs]
    rng = np.random.default_rng(7007)
    for step, history in enumerate(([-1, 0], [0, 42]), 1):
        program_feeds = None
        if combined:
            start = (step - 1) * 5120
            program_feeds = {"pcm": pcm[start : start + 7440]}
            x, = frontend.run(["x"], program_feeds)
        else:
            x = rng.standard_normal((1, 45, 80), dtype=np.float32)
        encoded, state = compare_turn(encoder, {"x": x}, state, inputs, outputs, program_feeds=program_feeds)
        assert encoded["encoder_out"].shape == (1, 8, 512)
        assert encoded["cache115"].item() == step * 16
        predicted, _ = compare_turn(predictor, {"y": np.array([history], np.int64)})
        feeds = {"encoder_out": encoded["encoder_out"][:, 0], **predicted}
        scores, _ = compare_turn(joiner, feeds)
        assert scores["logit"].shape == (1, 16000)


def paired_peers(package):
    source = os.getenv("NXRT_COHERE")
    if not source:
        pytest.skip("Set NXRT_COHERE to the offline snapshot with original relative paths")
    catalog = CATALOGUE.parents[2] / "mobile/catalog"
    pins = [json.loads(p) for p in json.loads((catalog / "cohere.json").read_text())]
    for pin in pins:
        path = Path(source) / pin["filename"]
        verify_pin(path, pin)
        name = "alignment_tokenizer.json" if path.parent.name == "alignment_tokenizer" else path.name
        shutil.copyfile(path, package / name)
    shutil.copyfile(CATALOGUE / "mobile/nanoFeatures-paired.yaml", package / "inference_metadata.yaml")
    return [
        (nxrt.load(package / graph), nxrt.load(package, program=role))
        for graph, role in (("encoder_model_q4.onnx", "encode"), ("decoder_model_merged_q4.onnx", "decode"))
    ]


@pytest.mark.parametrize("combined", [False, True], ids=["standalone", "paired"])
def test_cohere_stages(tmp_path, combined):
    if combined:
        encoder, decoder = paired_peers(tmp_path)
    else:
        encoder = speech_stage(tmp_path, "nanoEncoder", "cohere", 0)
        decoder = speech_stage(tmp_path, "nanoDecoder", "cohere", 2)
    rng = np.random.default_rng(7007)

    def epoch(features):
        encoded, _ = compare_turn(encoder, {"input_features": features})
        assert set(encoded) == {"last_hidden_state", "word_timestamp_logits", "word_boundary_logits"}
        names = [f"{i}.{part}.{kind}" for i in range(4)
                 for part in ("decoder", "encoder") for kind in ("key", "value")]
        inputs = ["past_key_values." + name for name in names]
        outputs = ["present." + name for name in names]
        initial = [np.zeros((1, 4 if "decoder" in name else 8, 0, 128), np.float32) for name in names]
        state = (initial, initial)
        for tokens, length in [([1, 2, 3], 3), ([4], 4)]:
            feeds = {"encoder_hidden_states": encoded["last_hidden_state"], "input_ids": np.array([tokens], np.int64)}
            decoded, state = compare_turn(decoder, feeds, state, inputs, outputs)
            assert decoded["logits"].shape[-1] == 16384
            assert decoded["cache0"].shape[2] == length
            if length == 3:
                prompt = decoded
        return prompt, decoded

    a = rng.standard_normal((1, 80, 128), dtype=np.float32)
    first = epoch(a)
    if combined:
        other = epoch(rng.standard_normal((1, 96, 128), dtype=np.float32))
        assert first[0]["cache2"].shape[2] != other[0]["cache2"].shape[2]
        assert not np.array_equal(first[0]["logits"], other[0]["logits"])
        for original, replay in zip(first, epoch(a), strict=True):
            for name, array in original.items():
                np.testing.assert_allclose(replay[name], array, rtol=1e-5, atol=1e-5, err_msg=name)


@pytest.mark.parametrize(("stage", "seeded"), [("mnli", False), ("mms", False), ("mms", True)])
def test_pinned_text_program(tmp_path, stage, seeded):
    root = os.getenv("NXRT_CATALOG_ROOT")
    if not root:
        pytest.skip("Set NXRT_CATALOG_ROOT to the offline mobile catalogue")
    catalog = CATALOGUE.parents[2] / "mobile/catalog"
    folder = Path(root) / stage
    pin = json.loads((catalog / f"{stage}.json").read_text())
    graph = folder / Path(pin["filename"]).name
    verify_pin(graph, pin)
    pair = stage == "mnli"
    resource = "mnli_tokenizer" if pair else "mms_vocab"
    pin = json.loads((catalog / f"{resource}.json").read_text())
    asset = folder / pin["filename"]
    verify_pin(asset, pin)
    if seeded:
        # Keep the original random operators in the shipped graph. Add seeds
        # to a separate copy so two fresh sessions consume identical draws.
        model = ModelProto.FromString(graph.read_bytes())
        random = [n for n in model.graph.node if n.op_type == "RandomNormalLike"]
        assert len(random) == 2
        for seed, node in enumerate(random, start=1):
            node.attribute.append(helper.make_attribute("seed", float(seed)))
        graph = tmp_path / "seeded.onnx"
        graph.write_bytes(model.SerializeToString())
    package = tmp_path / f"{stage}.nxrtpackage"
    with ZipFile(package, "w") as archive:
        archive.write(catalog / "workflows" / stage / "inference_metadata.json", "inference_metadata.json")
        archive.write(graph, "model.onnx")
        archive.write(asset, "pair.json" if pair else "vocab.json")
    prepared = nxrt.load(package, program="main")
    direct = nxrt.load(graph)
    output = "logits" if pair else "waveform"
    for words in ([7592], [7592, 2088]) if pair else ([6, 18], [6, 7, 21, 21, 22]):
        ids = [101, *words, 102, 7592, 102] if pair else [0, *(x for w in words for x in (w, 0))]
        tokens = np.array([ids], np.int64)
        feeds = {"input_ids": tokens, "attention_mask": np.ones_like(tokens)}
        if pair:
            segments = np.zeros_like(tokens)
            segments[:, -2:] = 1
            feeds["token_type_ids"] = segments
        result = prepared.run(feeds)
        (expected,) = direct.run([output], feeds)
        assert set(result) == {output}
        assert result[output].dtype == expected.dtype == np.float32
        assert np.isfinite(result[output]).all()
        if pair or seeded:
            np.testing.assert_allclose(result[output], expected, rtol=1e-5, atol=1e-5)
        if not pair:
            for samples in (result[output], expected):
                assert samples.ndim == 2 and samples.shape[0] == 1
                assert 0 < samples.shape[1] <= 30 * 16000
                assert np.isfinite(samples).all() and np.abs(samples).max() > 1e-5
