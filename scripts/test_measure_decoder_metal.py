import unittest

from measure_decoder_metal import counts, samples


def call(nodes):
    return (
        f"drift-metal inputs=1 graph_nodes={nodes} encode_ms=2 wait_ms=1 "
        "read_ms=0.5 gpu_ms=4 gpu_span_ms=3"
    )


def trace():
    lines = [call(50)]
    for number, labels in enumerate((("Function", "Inline"), ("Inline", "Function")), 1):
        lines.append(f"SEED,{number},42")
        for label in labels:
            lines.extend([call(7), call(8), call(5), call(4)])
            lines.append(f"SAMPLE,{number},{label},6,2,1000000,11000000,12000000")
    return lines + ["test result: ok."]


def parse(lines):
    return samples(lines, "example", counts("7:1,8:1"), counts("4:1,5:1"))


class TimingTest(unittest.TestCase):
    def test_elapsed_span_and_first_group(self):
        rows = parse(trace())
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[2], ["example", 2, "Inline", 2, 10, 6, 1, 3, 666.666667, 400])
        self.assertEqual(counts("7:2"), [7, 7])

    def test_partial_trace(self):
        for lines in ([], trace()[:-1], trace()[:-6] + trace()[-1:], trace() * 2):
            with self.assertRaises(ValueError):
                parse(lines)

    def test_wrong_order_or_histogram(self):
        for index, nodes in ((2, 8), (4, 4)):
            lines = trace()
            lines[index] = call(nodes)
            with self.assertRaises(ValueError):
                parse(lines)

    def test_overlapping_or_missing_timing(self):
        for value in ("nan", "5", "-1", "0.1"):
            lines = trace()
            lines[4] = call(5).replace("gpu_span_ms=3", f"gpu_span_ms={value}")
            if value == "0.1":
                lines[4] = lines[4].replace("gpu_span_ms", "unknown")
            with self.assertRaises((ValueError, KeyError)):
                parse(lines)


if __name__ == "__main__":
    unittest.main()
