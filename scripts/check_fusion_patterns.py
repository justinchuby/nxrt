# /// script
# requires-python = ">=3.10"
# dependencies = ["tree-sitter==0.25.2", "tree-sitter-rust==0.24.0"]
# ///
"""Audit graph DSL literals, format templates and procedural Rust matchers.

Run with uv run scripts/check_fusion_patterns.py. Compare syntax only. Separate
semantic proofs (including different rounding contracts) still need review.
"""

from collections import Counter, defaultdict
from pathlib import Path
import re

import tree_sitter_rust
from tree_sitter import Language, Parser, Query, QueryCursor

ROOT = Path(__file__).resolve().parents[1]
LANG = Language(tree_sitter_rust.language())
PARSER = Parser(LANG)
ITEMS = Query(LANG, "(function_item) @fn [(string_literal) (raw_string_literal)] @str")
TOKENS = re.compile(
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\#.*|[a-zA-Z_]\w*(?:\.\w+)*|"""
    r"""\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|=>|::|\.\.\.|[^\s;])"""
)


def normalize(expr):
    """Rename only value bindings. Keep named arguments, literals and op domains."""
    tokens = [t for t in TOKENS.findall(expr) if not t.startswith("#")]
    names = {}
    depth = 0
    args = True
    for i, token in enumerate(tokens):
        prev = tokens[i - 1] if i else ""
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if token == "=>":
            args = False
        elif token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif (token.isidentifier() and token not in ("slots", "optional", "return", "_")
              and nxt not in ("(", "::") and prev != "::"):
            if depth and nxt == "=":
                continue
            if (args and depth == 1 and prev in ("(", ",", "...")) or (
                not depth and nxt in ("=", ",")
            ):
                names.setdefault(token, f"v{len(names)}")
            tokens[i] = names.get(token, token)
    text = " ".join(tokens)
    text = re.sub(
        r"(?<!: )\b(Add|Mul) \( (v\d+) , (v\d+) \)",
        lambda m: m[1] + " ( " + " , ".join(sorted((m[2], m[3]))) + " )",
        text,
    )
    return re.sub(r"((?:Add|Mul) \( v\d+ , v\d+ \)) \| \1", r"\1", text)


def production(node):
    while node:
        if node.type in ("function_item", "mod_item", "const_item", "static_item"):
            prev = node.prev_named_sibling
            while prev and prev.type in ("attribute_item", "line_comment", "block_comment"):
                if prev.type == "attribute_item" and re.search(rb"#\[(?:test\b|cfg\(test\))", prev.text):
                    return False
                prev = prev.prev_named_sibling
        node = node.parent
    return True


def procedural(function):
    """Fingerprint matcher bodies with alpha-renamed parameters and local bindings."""
    bindings = {}
    for param in function.child_by_field_name("parameters").named_children:
        pattern = param.child_by_field_name("pattern")
        if pattern and pattern.type == "identifier":
            bindings.setdefault(pattern.text, len(bindings))
    stack = [function.child_by_field_name("body")]
    while stack:
        n = stack.pop()
        if n.type in ("line_comment", "block_comment"):
            continue
        if n.type in ("let_declaration", "let_condition", "parameter"):
            pattern = n.child_by_field_name("pattern")
            if pattern and pattern.type == "identifier":
                bindings.setdefault(pattern.text, len(bindings))
        if n.type == "identifier" and n.text in bindings:
            yield bindings[n.text]
        elif not n.children or n.type in ("string_literal", "raw_string_literal"):
            yield n.text
        else:
            stack.extend(reversed(n.children))


def scan(source):
    tree = PARSER.parse(source)
    captures = QueryCursor(ITEMS).captures(tree.root_node)
    for string in captures.get("str", []):
        raw = string.text
        if b"=>" not in raw or b"return" not in raw or not production(string):
            continue
        expr = raw[raw.index(b'"') + 1:raw.rindex(b'"')].decode()
        if not raw.startswith(b"r"):
            expr = expr.replace(r'\"', '"').replace("\\\n", "")
        if not expr.strip().startswith("(") or not expr.rstrip().endswith("}"):
            continue
        macro = string.parent
        while macro and macro.type == "token_tree":
            macro = macro.parent
        template = macro and macro.type == "macro_invocation" and macro.text.startswith(b"format!")
        if template:
            # Keep named interpolation references. Unknown runtime arguments
            # are part of the key so unrelated generators are not conflated.
            expr = expr.replace("{{", "{").replace("}}", "}")
            expr += macro.text.split(raw, 1)[1].decode()[:-1]
        yield "template" if template else "literal", normalize(expr), string.start_point.row + 1
    for fn in captures.get("fn", []):
        if not production(fn):
            continue
        body = fn.child_by_field_name("body")
        if not body or not re.search(rb"\b(op_type|capture_node|capture_value|match_at|is_default_domain|PatternBuilder)\b", body.text):
            continue
        # Short type guards and ordinary kernel dispatch are not graph patterns.
        if not re.search(rb"\b(producer|consumers|uses|inputs|outputs|capture_value|PatternBuilder)\b", body.text):
            continue
        fingerprint = tuple(procedural(fn))
        if len(fingerprint) >= 45:
            yield "procedure", fingerprint, fn.start_point.row + 1


def check():
    example = normalize("(x) => { y = Sigmoid(x); z = Mul(x,y); return z }")
    assert example == normalize("(a)=>{ gate=Sigmoid(a) out=Mul(gate,a) return out }")
    assert example != normalize("(a,b)=>{ gate=Sigmoid(a) out=Mul(gate,b) return out }")
    for x, y in [("Div(a,b)", "Div(b,a)"), ("F(a,alpha=1)", "F(a,beta=1)"),
                 ('F(a,mode="x")', 'F(a,mode="y")'), ("F(a)", "vendor::F(a)")]:
        assert normalize(f"(a,b)=>{{x={x} return x}}") != normalize(f"(a,b)=>{{x={y} return x}}")
    sample = b'fn f(){format!(r#"(a)=>{{x={op}(a) return x}}"#);} // "(x)=>{return x}"'
    assert [k for k, _, _ in scan(sample)] == ["template"]
    body = b'fn first(n:&Node){let x=n.inputs(); if n.op_type=="Add" && x.len()==2 && n.outputs().len()==1 {return Some(x[0]);} None}'
    renamed = body.replace(b"first", b"another").replace(b"n:", b"arg:").replace(b"n.", b"arg.").replace(b"x", b"v")
    proof = list(scan(body))
    assert len(proof) == 1 and proof == list(scan(renamed))
    assert proof != list(scan(renamed.replace(b"Add", b"Mul")))
    groups = defaultdict(list)
    counts = Counter()
    for path in sorted((ROOT / "crates").glob("*/src/**/*.rs")):
        if "tests" in path.parts or path.stem.endswith("tests"):
            continue
        source = path.read_bytes()
        if not any(t in source for t in (b"=>", b"op_type", b"PatternBuilder", b"capture_value", b"is_default_domain")):
            continue
        for kind, key, line in scan(source):
            counts[kind] += 1
            groups[key].append(f"{path.relative_to(ROOT)}:{line}")
    print("Checked", dict(counts))
    if example not in groups or not all(counts[k] for k in ("literal", "template", "procedure")):
        raise SystemExit("Missing matcher category or SiLU example. Check the Rust pattern parser.")
    duplicates = ["\n".join(sorted(locations)) for locations in groups.values() if len(locations) > 1]
    if duplicates:
        raise SystemExit("Share the repeated pattern or distinguish its semantics\n" + "\n\n".join(duplicates))


if __name__ == "__main__":
    check()
