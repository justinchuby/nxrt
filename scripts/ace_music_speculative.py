"""Build a single-request speculative score loop from ordinary ONNX invocations."""

import onnx

if __package__:
    from . import ace_music_audio_workflow as audio
else:
    import ace_music_audio_workflow as audio


def _component(directory, name):
    model = onnx.load(directory / f"{name}.onnx", load_external_data=False)
    types = {
        onnx.TensorProto.FLOAT: "float32", onnx.TensorProto.BFLOAT16: "bfloat16",
        onnx.TensorProto.FLOAT16: "float16", onnx.TensorProto.INT64: "int64",
        onnx.TensorProto.BOOL: "bool",
    }

    def ports(values):
        result = {}
        for v in values:
            t = v.type.tensor_type
            shape = [dim.dim_param or dim.dim_value for dim in t.shape.dim]
            result[v.name] = (types[t.elem_type], [1 if d == "batch" else d for d in shape])
        return result

    return audio._component(name, ports(model.graph.input), ports(model.graph.output))


def workflow(directory, root, depth, *, policy="verify_policy"):
    """Prefill once, then commit each recurrent visit independently at the policy boundary."""
    if type(depth) is not int or depth < 1:
        raise ValueError(f"Expected a positive target loop depth, got {depth}")
    condition, _, *render = root["steps"]
    inputs = {k: v for k, v in root["inputs"].items()
              if k not in ("package.active", "package.done", "package.accepted_len", "package.kv_empty_seed")}
    state = {k: v for k, v in root["state"].items()
             if k not in ("sequence", "active", "done", "accepted_len", "music_codes")}
    components = {k: v for k, v in root["components"].items() if not k.startswith("lm_")}
    setup = [condition]
    body = []
    carried = []

    def literal(name, contract, value):
        inputs[name] = {
            "contract": contract, "source": {"kind": "literal"},
            "role": {"kind": "opaque"}, "required": False, "default": value,
        }
        return name

    def carry(cell, contract, initial, next_value, *, cache=False):
        recurrence = ({"kind": "bounded", "axis": 2, "max": "package.sequence_capacity"}
                      if cache else {"kind": "invariant"})
        state[cell] = {"contract": contract, "initializer": initial,
                       "scope": "invocation", "recurrence": recurrence}
        carried.append({"cell": cell, "next": next_value})
        return cell

    def ports(name):
        if name not in components:
            components[name] = _component(directory, name)
        return components[name]["ports"]

    def invoke(steps, name, prefix, bindings):
        spec = ports(name)
        outputs = {k: f"{prefix}.{k}" for k in spec["outputs"]}
        steps.append(audio._invoke(name, {k: bindings[k] for k in spec["inputs"]}, outputs))
        return outputs

    visits = [("prelude", "prelude.0"), *(("recurrent_block", f"recurrent.{i}") for i in range(depth)),
              ("coda", "coda.0")]
    caches = {}

    def target(steps, phase, tokens, commits=None):
        values = {"input_ids": tokens}
        taps = {}
        for stage, visit in visits:
            name = f"{phase}_{stage}"
            cache = {}
            for key, contract in ports(name)["inputs"].items():
                if key in values:
                    continue
                cell = f"cache.{visit}.{key}"
                if phase == "prefill":
                    shape = list(contract["shape"])
                    if key.startswith("past_"):
                        shape[2] = 0
                    cache[key] = literal(f"zero.{cell}", {**contract, "shape": shape}, 0.0)
                else:
                    cache[key] = cell
            result = invoke(steps, name, f"{phase}.{visit}", values | cache)
            for port, value in result.items():
                if port.startswith("tap.") or port == "hidden":
                    taps[f"{visit}.{port}"] = value
            if stage == "prelude":
                values = {"prelude_write": result["hidden"], "state_in": result["init_state"]}
            elif stage == "recurrent_block":
                values = {"prelude_write": values["prelude_write"], "state_in": result["hidden"]}
            if phase == "prefill":
                caches[visit] = result
            else:
                committed = invoke(commits, f"commit_{stage}", f"commit.{visit}", result | {"rejected": "decision.rejected"})
                for key in cache:
                    present = key.replace("past_", "present_").replace("_in.", "_out.")
                    carry(cache[key], ports(name)["inputs"][key], caches[visit][present], committed[key],
                          cache=key.startswith("past_"))
            if stage == "recurrent_block" and visit == f"recurrent.{depth - 1}":
                values = {"hidden": result["hidden"]}
        return result["logits"], taps

    def positions(op, prefix):
        length = op.Squeeze(op.Shape(prefix, start=1, end=2), [0])
        return (op.Unsqueeze(op.Range(0, length, 1), [0]),)

    audio._save_helper(directory, "prefix_positions", positions,
                       {"prefix": (audio.I, [1, "sequence"])}, {"positions": (audio.I, [1, "sequence"])})
    zero = literal("package.zero", audio._contract(audio.COUNT), 0)
    prefix = root["state"]["sequence"]["initializer"]
    logits, taps = target(setup, "prefill", prefix)
    first = invoke(setup, "token_policy", "first", {
        "logits": logits, "codes": "empty_codes", "draws": "draws", "index": zero,
    })
    pos = invoke(setup, "prefix_positions", "prompt", {"prefix": prefix})
    seed = invoke(setup, "draft_append", "seed", taps | pos)
    history = {"past." + key: "draft." + key for key in seed}
    policy_inputs = {"codes": "music_codes", "draws": "draws", "index": "cursor"}
    proposal_inputs = history | policy_inputs | {"anchor": "anchor"}
    if "allow_stop" in ports("draft_propose")["inputs"]:
        proposal_inputs["allow_stop"] = literal(
            "package.allow_stop", ports("draft_propose")["inputs"]["allow_stop"], False
        )
    proposals = invoke(body, "draft_propose", "proposal", proposal_inputs)
    commits = []
    logits, taps = target(body, "verify", proposals["input_ids"], commits)
    uniforms = {name: name for name in ("accept_draws", "redraws") if name in ports(policy)["inputs"]}
    outputs = {"audio": root["outputs"]["audio"]}
    if "counts" in ports(policy)["inputs"]:
        contract = ports(policy)["inputs"]["counts"]
        initial = literal("package.zero_counts", contract, 0)
        policy_inputs["counts"] = carry("counts", contract, initial, "decision.updated_counts")
        outputs["verification_counts"] = {"contract": contract, "role": "tensor", "stage": "pre_adapter"}
        render.insert(0, {"kind": "emit", "value": "counts", "output": "verification_counts", "mode": "replace"})
    decision = invoke(body, policy, "decision", policy_inputs | proposals | uniforms | {"logits": logits})
    body.extend(commits)
    updated = invoke(body, "draft_extend", "extended", history | taps | decision)
    for key, value in seed.items():
        past = "past." + key
        carry(history[past], ports("draft_extend")["inputs"][past], value, updated[key], cache=True)
    for cell, initial, port in (
        ("music_codes", "updated", "updated"), ("cursor", "accepted_len", "cursor"),
        ("anchor", "token", "token"), ("active", "active", "active"),
    ):
        carry(cell, ports(policy)["outputs"][port], first[initial], decision[port])
    loop = {"kind": "loop", "steps": body, "carried": carried, "continue_when": "active",
            "max_iterations": "request.max_iterations", "termination": "predicate"}
    return {"inputs": inputs, "outputs": outputs,
            "components": components, "state": state, "steps": [*setup, loop, *render]}
