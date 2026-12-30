"""Find duplicated literal graph patterns, independent of local SSA spelling."""

import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Match both ordinary and raw Rust strings. Dynamic format strings and
# procedural recognizers still need review against the shared proofs.
PATTERN = re.compile(r'"\s*(\([^"{}]*\)\s*=>\s*\{[^"]*?\breturn\s+[^"]*?\})\s*"')


def normalize(expr):
    names = {}

    def ident(match):
        token = match[0]
        suffix = expr[match.end():].lstrip()
        if token in ("return", "slots", "optional") or "." in token or suffix.startswith(("(", "::")):
            return token
        return names.setdefault(token, f"v{len(names)}")

    text = re.sub(r"[A-Za-z_][\w.]*", ident, expr)
    text = re.sub(r"[;\s]", "", text)
    text = re.sub(
        r"(?<![\w:.])(Add|Mul)\((v\d+),(v\d+)\)",
        lambda m: m[1] + "(" + ",".join(sorted((m[2], m[3]))) + ")",
        text,
    )
    # Explicitly spelling both orders does not create a second proof.
    return re.sub(r"((?:Add|Mul)\(v\d+,v\d+\))\|\1", r"\1", text)


def inventory():
    patterns = defaultdict(list)
    for path in sorted((ROOT / "crates").glob("*/src/**/*.rs")):
        if "tests" in path.parts or path.stem.endswith("tests"):
            continue
        source = path.read_text().split("#[cfg(test)]\nmod tests")[0]
        if "=>" not in source:
            continue
        for match in PATTERN.finditer(source):
            line = source.count("\n", 0, match.start()) + 1
            patterns[normalize(match[1])].append(f"{path.relative_to(ROOT)}:{line}")
    return patterns


def check():
    example = normalize("(x) => { y = Sigmoid(x); z = Mul(x,y); return z }")
    assert example == normalize("(a)=>{ gate=Sigmoid(a) out=Mul(gate,a) return out }")
    assert example != normalize("(a,b)=>{ gate=Sigmoid(a) out=Mul(gate,b) return out }")
    assert normalize("(a,b)=>{ x=Div(a,b) return x }") != normalize("(a,b)=>{ x=Div(b,a) return x }")
    patterns = inventory()
    if not patterns or example not in patterns:
        raise SystemExit("Expected the shared SiLU rule. Check the literal pattern parser.")
    duplicates = ["\n".join(locations) for locations in patterns.values() if len(locations) > 1]
    if duplicates:
        raise SystemExit("Share the repeated pattern or distinguish its semantics\n" + "\n\n".join(duplicates))
    print(f"Checked {len(patterns)} literal graph patterns")


if __name__ == "__main__":
    check()
