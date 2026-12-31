"""Exercise preservation across ONNX encodings, shared blobs and package assets."""

import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
from repack_external_data import ALIGN, FORMATS, repack


def external(name, location, offset, length=None):
    tensor = TensorProto(name=name, data_type=TensorProto.UINT8, dims=[2])
    tensor.data_location = TensorProto.EXTERNAL
    for key, value in (("location", location), ("offset", offset), ("length", length)):
        if value is not None:
            tensor.external_data.add(key=key, value=str(value))
    return tensor


def graph(path, *weights):
    model = helper.make_model(
        helper.make_graph([], "graph", [], [], initializer=weights)
    )
    model.metadata_props.add(
        key="nxrt.inference_metadata", value='{"schema_version":3}'
    )
    fmt = next(v for k, v in FORMATS.items() if path.name.endswith(k))
    path.write_bytes(onnx.serialization.registry.get(fmt).serialize_proto(model))


class RepackTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.src = self.root / "original"
        self.dst = self.root / "result"
        self.src.mkdir()
        (self.src / "data").mkdir()
        (self.src / "data/first").write_bytes(b"junkABmoreCD")
        (self.src / "second").write_bytes(b"oldEF")

    def test_preserves_shared_ranges_and_assets(self):
        for ext in FORMATS:
            graph(
                self.src / ("peer" + ext),
                external("a", "data/first", 4, 2),
                external("b", "data/first", 10),
                external("c", "second", 3),
            )
        assets = {
            "inference_metadata.json": b'{"schema_version":3}\n',
            "data/tokenizer.json": b'{"unknown":true}',
            "manifest.json": b"{}",
            "audio.bin": b"\xff\x00",
        }
        for name, value in assets.items():
            (self.src / name).write_bytes(value)
        repack(self.src, self.dst)
        for name, value in assets.items():
            self.assertEqual((self.dst / name).read_bytes(), value)
        self.assertEqual((self.src / "data/first").read_bytes(), b"junkABmoreCD")
        self.assertEqual((self.dst / "data/first").stat().st_size, ALIGN + 2)
        self.assertEqual((self.dst / "second").read_bytes(), b"EF")
        for ext, fmt in FORMATS.items():
            model = onnx.load(self.dst / ("peer" + ext), format=fmt)
            self.assertEqual(model.metadata_props[0].value, '{"schema_version":3}')
            self.assertEqual(
                [t.raw_data for t in model.graph.initializer], [b"AB", b"CD", b"EF"]
            )

    def test_same_output_before_and_after_repack(self):
        node = helper.make_node("Identity", ["tokens"], ["result"])
        output = helper.make_tensor_value_info("result", TensorProto.UINT8, [2])
        model = helper.make_model(
            helper.make_graph(
                [node],
                "read",
                [],
                [output],
                initializer=[external("tokens", "second", 3, 2)],
            )
        )
        (self.src / "tokens.onnx").write_bytes(model.SerializeToString())
        repack(self.src, self.dst)
        for folder in [self.src, self.dst]:
            reader = ReferenceEvaluator(onnx.load(folder / "tokens.onnx"))
            self.assertEqual(reader.run(None, {})[0].tolist(), [69, 70])

    def test_refuse_to_drop_unrecognized_fields(self):
        tensor = external("foo", "second", 3, 2)
        tensor.external_data.add(key="checksum", value="original")
        graph(self.src / "model.onnx", tensor)
        with self.assertRaisesRegex(ValueError, "checksum"):
            repack(self.src, self.dst)
        self.assertFalse(self.dst.exists())

    def test_nested_attribute(self):
        tensor = external("value", "second", 3, 2)
        node = helper.make_node("Constant", [], ["x"], value=tensor)
        model = helper.make_model(helper.make_graph([node], "constants", [], []))
        (self.src / "other.onnx").write_bytes(model.SerializeToString())
        repack(self.src, self.dst)
        actual = onnx.load(self.dst / "other.onnx")
        self.assertEqual(actual.graph.node[0].attribute[0].t.raw_data, b"EF")

    def test_refuse_invalid_input_without_publication(self):
        for location, offset, length in [
            ("../escape", 0, 1),
            ("missing", 0, 1),
            ("second", 4, 2),
            ("second", -1, 1),
        ]:
            with self.subTest(location=location, offset=offset):
                graph(
                    self.src / "model.onnx", external("test", location, offset, length)
                )
                with self.assertRaisesRegex(ValueError, "test"):
                    repack(self.src, self.dst)
                self.assertFalse(self.dst.exists())

    def test_reject_overwrite_and_links(self):
        graph(self.src / "model.onnx", external("v", "second", 3, 2))
        for target in [self.src, self.src / "nested", self.root]:
            with self.assertRaisesRegex(ValueError, "new directory"):
                repack(self.src, target)
        (self.src / "link").symlink_to(self.src / "second")
        with self.assertRaisesRegex(ValueError, "links"):
            repack(self.src, self.dst)
        self.assertEqual((self.src / "second").read_bytes(), b"oldEF")


if __name__ == "__main__":
    unittest.main()
