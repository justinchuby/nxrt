"""Check catalogue coverage, lexical scope and source graph calls. Requires PyYAML."""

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


def check_program(doc, program, original, components):
    calls = iter(source_calls(original["steps"]))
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
                src = next(calls)
                c = doc["components"][args["component"]]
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
                assert args["outputs"] == src["outputs"]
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
    assert next(calls, None) is None
    assert all(k in published or v.get("optional") for k, v in outputs.items())


def check(path):
    text = path.read_text()
    source = ROOT / text.splitlines()[0].removeprefix("# Source: ")
    pipeline = yaml.safe_load(source.read_text())["pipeline"]
    doc = yaml.safe_load(text)
    assert doc["schema_version"] == "v3"
    programs = doc["programs"]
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
        check_program(doc, program, workflows[name], pipeline["workflow"]["components"])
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
    mobile = {
        p
        for p in (ROOT / "mobile/catalog/workflows").glob("*/*.json")
        if "pipeline" in yaml.safe_load(p.read_text())
    }
    assert (catalogue | mobile) <= seen, (catalogue | mobile) - seen
    assert len(seen) == len(catalogue) + len(mobile) + 3
    print(f"Checked {len(seen)} documents and {count} programs")
