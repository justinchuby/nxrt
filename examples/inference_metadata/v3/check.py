"""Check catalogue coverage, lexical scope and source graph calls. Requires PyYAML."""

from copy import deepcopy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def source_calls(steps):
    for step in steps:
        if step["kind"] == "invoke":
            yield step
        yield from source_calls(step.get("setup", []))
        yield from source_calls(step.get("steps", []))
        for case in step.get("cases", {}).values():
            yield from source_calls([case])
        if "default" in step:
            yield from source_calls([step["default"]])


def check_source_call(c, args, src, components):
    impl = components[src["component"]]["implementation"]
    if "slots" in c:
        assert len(c["slots"]) == len(src["state_groups"])
        assert c["graph"] == f"opaque/{src['component']}.onnx"
    elif "artifact" in impl:
        assert c["graph"] == impl["artifact"]
    else:
        assert "@" in c["host"]
    expected = src["inputs"].copy()
    if src["component"] == "decoder" and "latent" in args["inputs"]:
        expected["latent"] = "latent"
    assert expected.items() <= args["inputs"].items()
    expected_outputs = src["outputs"].copy()
    if "slots" not in c and src.get("state_groups"):
        # The tiny fixture keeps one explicit tensor ABI per pass.
        prefix = src["state_groups"][0].removesuffix("_kv").removeprefix("recur_")
        for name, past, present in (
            ("k", "past_key.0", "present_key.0"),
            ("v", "past_value.0", "present_value.0"),
            ("ssm", "ssm_in.0", "ssm_out.0"),
            ("conv", "conv_in.0", "conv_out.0"),
        ):
            assert args["inputs"][past] == f"{prefix}.{name}"
            expected_outputs[present] = f"next.{prefix}.{name}"
    assert args["outputs"] == expected_outputs


def check_program(doc, program, original=None, components=None):
    calls = source_calls(original["steps"]) if original is not None else None
    outputs = program["outputs"]
    names = set(program["inputs"])
    guarded = {}
    for name, port in program["inputs"].items():
        if "present_as" in port:
            flag = port["present_as"]
            assert flag not in names
            names.remove(name)
            names.add(flag)
            guarded[flag] = name
    constants = program.get("constants", {})
    assert names.isdisjoint(constants)
    names.update(constants)

    def walk(body, scope):
        guaranteed = set()

        def bind(name):
            assert name not in scope, ("shadowed", name)
            scope.add(name)

        def read(name):
            assert name in scope, ("unbound", name)

        for step in body:
            [(op, args)] = step.items()
            if op == "invoke":
                c = doc["components"][args["component"]]
                if calls is not None:
                    check_source_call(c, args, next(calls), components)
                for value in args["inputs"].values():
                    read(value)
                for value in args["outputs"].values():
                    bind(value)
            elif op == "branch":
                read(args["when"])
                arms = [scope.copy(), scope.copy()]
                if args["when"] in guarded:
                    arms[0].add(guarded[args["when"]])
                left = walk(args["then"], arms[0])
                right = walk(args["else"], arms[1])
                guaranteed.update(left & right)
                for name, pair in args.get("results", {}).items():
                    assert len(pair) == 2 and all(
                        v in arm for v, arm in zip(pair, arms)
                    )
                    bind(name)
            elif op == "loop":
                inner = scope.copy()
                guaranteed.update(walk(args.get("setup", []), inner))
                assert args["limit"] in inner
                carry = args.get("carry", {})
                assert inner.isdisjoint(carry)
                for slot in carry.values():
                    assert slot["initial"] in inner, slot
                    if "bound" in slot:
                        assert slot["bound"]["max"] in inner
                inner.update(carry)
                assert args["while"] in inner
                if "index" in args:
                    assert args["index"] not in inner
                    inner.add(args["index"])
                walk(args["body"], inner)
                for name, slot in carry.items():
                    assert slot["next"] in inner, slot
                    bind(name)
            elif op == "emit":
                if args.get("mode") != "finalize":
                    read(args["value"])
                else:
                    assert outputs[args["output"]]["family"] == "revisions"
                    assert args["output"] in guaranteed
                key = args["output"]
                assert key in outputs
                if args.get("mode") == "append":
                    assert 0 <= args["axis"] < len(outputs[key]["shape"])
                guaranteed.add(key)
            else:
                raise ValueError(op)
        return guaranteed

    published = walk(program["body"], names)
    assert calls is None or next(calls, None) is None
    assert all(k in published or v.get("optional") for k, v in outputs.items())


def check_roles(programs, params):
    # The driver sees public signatures only, never local values.
    draft, target = programs["propose"], programs["verify"]
    assert params["draft"] in draft["outputs"]
    assert target["inputs"]["input_ids"]["dtype"] == "int64"
    assert "logits" in target["outputs"]
    for pair in params["feedback"].values():
        role = programs[pair["role"]]
        before = role["inputs"][pair["input"]]
        after = role["outputs"][pair["output"]]
        assert before["dtype"] == after["dtype"]
        assert len(before["shape"]) == len(after["shape"])
    if ctx := params.get("context"):
        assert ctx["seed"] in target["outputs"]
        assert ctx["input"] in draft["inputs"]
        if "next" in ctx:
            assert ctx["next"] in draft["outputs"]
    for dest, src in params.get("shared_reads", {}).items():
        assert dest in draft["inputs"] and src in target["inputs"]


def check_split(doc, source):
    programs = doc["programs"]
    driver = doc["interfaces"]["speculate"]
    assert driver["programs"] == {"propose": "propose", "verify": "verify"}
    params = driver["parameters"]
    check_roles(programs, params)
    for role, original in zip(
        ("propose", "verify"), source_calls(source["steps"]), strict=True
    ):
        program = programs[role]
        first, *emits = program["body"]
        call = first["invoke"]
        key = original["component"]
        assert call["component"] == key
        graph = doc["components"][key]["graph"]
        expected_inputs = set(original["inputs"])
        expected_outputs = set(original["outputs"])
        if graph == "exports/propose_with_embedding.onnx":
            expected_inputs.remove("inputs_embeds")
            expected_inputs.add("token_ids")
            if "next" in params["context"]:
                expected_inputs.add("context")
        elif graph == "exports/verify_with_hidden.onnx":
            expected_outputs.add("hidden")
        else:
            assert graph == source["components"][key]["implementation"]["artifact"]
        assert expected_inputs == program["inputs"].keys()
        assert call["inputs"] == {k: k for k in expected_inputs}
        assert expected_outputs == program["outputs"].keys() == call["outputs"].keys()
        assert len(emits) == len(expected_outputs)
        assert {e["emit"]["output"]: e["emit"]["value"] for e in emits} == call[
            "outputs"
        ]

    # A hidden SSA result cannot satisfy an application binding.
    keys = [("propose", params["draft"]), ("verify", "logits")]
    if ctx := params.get("context"):
        keys.append(("verify", ctx["seed"]))
        if "next" in ctx:
            keys.append(("propose", ctx["next"]))
    for role, key in keys:
        broken = deepcopy(programs)
        del broken[role]["outputs"][key]
        try:
            check_roles(broken, params)
        except AssertionError:
            continue
        raise AssertionError(("accepted hidden output", role, key))


def check_contract_examples():
    fixtures = ROOT / "specs/contracts/examples"
    for name in ("tools", "decision"):
        doc = yaml.safe_load((fixtures / f"{name}.yaml").read_text())
        (interface,) = doc["interfaces"].values()
        params = interface["parameters"]
        program = doc["programs"][interface["program"]]

        def valid(bindings, name=name, program=program):
            if name == "tools":
                return (
                    bindings["prompt"] in program["inputs"]
                    and bindings["reply"] in program["outputs"]
                    and bindings["protocol"] == "tagged-json@v1"
                )
            ports = [bindings["tokens"], *bindings["set"]["inputs"].values()]
            return (
                len(ports) == len(set(ports)) == 7
                and set(ports) == program["inputs"].keys()
                and set(bindings["results"].values()) == program["outputs"].keys()
            )

        assert valid(params)
        broken = deepcopy(params)
        if name == "tools":
            broken["reply"] = "reply"  # local SSA value
        else:
            check(fixtures / "decision.yaml")
            broken["set"]["inputs"]["label_mask"] = broken["tokens"]
        assert not valid(broken)


def check(path):
    text = path.read_text()
    source = ROOT / text.splitlines()[0].removeprefix("# Source: ")
    authored = yaml.safe_load(source.read_text())
    doc = yaml.safe_load(text)
    assert doc["schema_version"] == "v3"
    programs = doc["programs"]
    if authored.get("schema_version") == "v3":
        assert authored == doc, f"{source}: v3 source and catalogue differ"
        for program in programs.values():
            check_program(doc, program)
    elif path.name.startswith(("20-", "22-", "24-")):
        check_split(doc, authored["pipeline"]["workflow"])
    else:
        pipeline = authored["pipeline"]
        workflows = {
            doc["default"]: pipeline["workflow"],
            **pipeline.get("additional_workflows", {}),
        }
        assert programs.keys() == workflows.keys()
        for name, program in programs.items():
            assert workflows[name]["outputs"].keys() <= program["outputs"].keys()
            if program.get("publication") == "provisional_revisions":
                assert all(o.get("protocol") for o in program["outputs"].values())
                assert {
                    s["emit"]["output"]
                    for s in program["body"]
                    if s.get("emit", {}).get("mode") == "finalize"
                } == program["outputs"].keys()
            check_program(
                doc, program, workflows[name], pipeline["workflow"]["components"]
            )
    for interface in doc.get("interfaces", {}).values():
        roles = interface.get("programs", {"main": interface.get("program")})
        assert set(roles.values()) <= programs.keys()
    if path.name == "starlingEncoder-transducer.yaml":
        encoder = programs["encode"]
        feedback = encoder["inputs"].keys() & encoder["outputs"].keys()
        assert len(feedback) == 116
        for port in feedback:
            incoming = encoder["inputs"][port]
            outgoing = encoder["outputs"][port]
            assert incoming["dtype"] == outgoing["dtype"]
            for a, b in zip(incoming["shape"], outgoing["shape"], strict=True):
                assert a == b or isinstance(b, str)
        params = doc["interfaces"]["transducer"]["parameters"]
        assert encoder["inputs"][params["pcm"]]["shape"] == [params["window"]]
        assert 0 < params["hop"] <= params["window"]
    if path.name == "nanoFeatures-paired.yaml":
        decoder = programs["decode"]
        feedback = decoder["inputs"].keys() & decoder["outputs"].keys()
        params = doc["interfaces"]["encoder_decoder"]["parameters"]
        assert params["vocab_size"] == decoder["outputs"]["logits"]["shape"][-1]
        assert 0 <= params["eos"] < params["vocab_size"]
        if authored["schema_version"] == "v2":
            tokenizer = authored["package"]["tokenizer"]
            assert params["vocab_size"] == tokenizer["vocab_size"]
            assert [params["eos"]] == tokenizer["special_tokens"]["eos_token_id"]
            assert [params["tokenizer"], params["alignment"]["tokenizer"]] == [
                asset["location"] for asset in tokenizer["artifacts"]
            ]
        assert len(feedback) == 16 and feedback == params["epoch"]["feedback"].keys()
    for extension in doc.get("extensions", {}).values():
        params = extension["parameters"]
        if "edges" in params:
            loops = [
                s["loop"] for s in programs[params["program"]]["body"] if "loop" in s
            ]
            assert len(loops) == len(params["edges"]) + 1
            for loop, edge in zip(loops[:-1], params["edges"], strict=True):
                assert edge["cell"] in loop["carry"]
                assert edge["first"] > edge["hold_back"] >= 0 and edge["stride"] > 0
    slots = set(doc.get("state", {}))
    groups = doc.get("groups", {})
    members = [s for g in groups.values() for s in g["members"]]
    assert len(members) == len(set(members)) and set(members) <= slots
    assert all(set(g.get("recover_with", [])) <= groups.keys() for g in groups.values())
    assert slots == {s for c in doc["components"].values() for s in c.get("slots", {})}
    return source, len(programs)


if __name__ == "__main__":
    check_contract_examples()
    seen = set()
    count = 0
    for path in sorted(HERE.rglob("*.yaml")):
        try:
            source, n = check(path)
        except Exception:
            print(path)
            raise
        assert source not in seen
        seen.add(source)
        count += n
    catalogue = set((HERE.parent / "catalogue").glob("*.yaml"))
    mobile = set()
    for p in (ROOT / "mobile/catalog/workflows").glob("*/*.json"):
        data = yaml.safe_load(p.read_text())
        if "pipeline" in data or data.get("schema_version") == "v3":
            mobile.add(p)
    assert (catalogue | mobile) <= seen, (catalogue | mobile) - seen
    assert len(seen) == len(catalogue) + len(mobile) + 3
    print(f"Checked {len(seen)} documents and {count} programs")
