"""Print a standalone release example for either side of the GGUF extraction.

Run this from the tree containing the paired fixture, not the historical tree.
Both binaries must use exactly the same input generation and timing code.
"""

import argparse
from pathlib import Path


def example(before: bool) -> str:
    crates = Path(__file__).resolve().parents[3] / "crates"
    tests = crates / "onnx-transformers-importer/tests"
    llama = (tests / "llama_native.rs").read_text()
    probe = (tests / "support/paired_import_probe.rs").read_text()
    oracle = crates / "onnx-gguf-importer/tests/support/gguf_decoder_oracle.rs"

    def section(start: str, end: str) -> str:
        pos = llama.index(start)
        return llama[pos:llama.index(end, pos)]

    # Snapshot only the GGUF arm without pulling current frontend or
    # inference dependencies into either historical binary.
    alias = "use nxrt_mobius::gguf as onnx_gguf_importer;" if before else ""
    return "".join([
        alias,
        """
use nxrt_ir::Graph;
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, OpenedWeightSource, WeightStore};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use std::{fs,path::Path,sync::{Arc,atomic::{AtomicUsize,Ordering}}};
use onnx_gguf_importer::BuildOptions;
#[allow(dead_code)]
mod oracle { use super::HEAD;
""",
        f'include!("{oracle}");\n',
        section("    pub fn gguf(fixture:", "    pub fn qwen("),
        " }\n",
        section("const HEAD: usize = 6;", "const EMBEDDING:"),
        section("#[derive(Debug, Default)]\nstruct Admission", "fn config()"),
        section("fn fixture()", "#[derive(Clone)]"),
        section("fn paired_gguf_options()", '#[path = "support/paired_import_probe.rs"]'),
        probe[probe.index("use std::time::Instant;"):probe.index("#[test]")],
        probe[probe.index("fn gguf()"):].replace("fn gguf()", "fn main()"),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=["before", "after"])
    print(example(parser.parse_args().side == "before"), end="")
