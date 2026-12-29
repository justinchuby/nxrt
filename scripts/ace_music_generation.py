"""Author the song caption -> codes -> stereo workflow for ACE-Music."""

import copy
import json
import math
import shutil

import numpy as np
import onnx
import onnx_ir as ir
import yaml
from tokenizers import Tokenizer

if __package__:
    from . import ace_music_audio_workflow as audio, onnx_verify
    from .prepare_ace_music_v1_flash import RESERVED, conditions
    from .ace_music_sampling import CODE_COUNT, FPS, MAX_PLAN_SECONDS, draws_for, noise_for, verification_draws
else:
    import ace_music_audio_workflow as audio
    import onnx_verify
    from prepare_ace_music_v1_flash import RESERVED, conditions
    from ace_music_sampling import CODE_COUNT, FPS, MAX_PLAN_SECONDS, draws_for, noise_for, verification_draws

TEXT_POSITIONS = 2048
LM_POSITIONS = 8192
INITIAL_STATE_ROWS = 24576
TOP_K = 100
REPETITION_WINDOW = 50
REPETITION_PENALTY = 1.2
ABC_WINDOW = 100
ABC_PENALTY = 1.005


FIELD_SEPARATOR = "<|im_end|>"


def _song_inputs(capacity, seed, *, speculative=False):
    noise = noise_for(seed, capacity, audio.LATENT_WIDTH)
    draws = draws_for(seed, capacity)
    verify = verification_draws(seed, capacity) if speculative else ()

    def build(op, frames):
        return (
            op.Slice(op.Constant(value=ir.tensor(noise)), [0], frames, [0]),
            op.Slice(op.Constant(value=ir.tensor(draws)), [0], frames, [0]),
            op.Expand([0], frames),
            *(op.Slice(op.Constant(value=ir.tensor(stream)), [0], frames, [0]) for stream in verify),
        )

    return build


def _conditioning(tokenizer, bpm, key, seed, capacity, *, lyrics_language=None, score=None, lm_tokenizer=None):
    capacity = min(capacity, MAX_PLAN_SECONDS * FPS)
    max_seconds = (capacity + FPS - 1) // FPS

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def lm_encode(text):
        return (lm_tokenizer or tokenizer).encode(text, add_special_tokens=False).ids

    has_lyrics = lyrics_language is not None
    vocal = has_lyrics and lyrics_language != "zxx"
    lm, prompt, lyric = conditions(
        "CAPTION_SLOT", bpm, key, max_seconds,
        language=lyrics_language, lyrics="LYRIC_SLOT" if has_lyrics else None, score=score,
    )
    before, middle, after = lm.split("CAPTION_SLOT", 2)
    if has_lyrics:
        delimiter = encode(FIELD_SEPARATOR)
        if len(delimiter) != 1:
            raise ValueError("the song tokenizer must encode the field separator as one special token")
        if vocal:
            user_head, user_tail = middle.split("LYRIC_SLOT")
        lyric_head, lyric_tail = lyric.split("LYRIC_SLOT")
    # Leading spaces in the YAML caption may form one BPE token with the first word.
    vocab = tokenizer.get_vocab()
    spaced = [
        vocab.get("Ġ" + tokenizer.id_to_token(i), -1)
        for i in range(tokenizer.get_vocab_size())
    ]
    sizes = [encode(str(i)) for i in range(max_seconds + 1)]
    offsets = np.cumsum([0] + [len(row) for row in sizes])
    digits = [token for row in sizes for token in row]
    sample_inputs = _song_inputs(capacity, seed)

    def build(op, tokens, frames):
        text = op.Squeeze(tokens, [0])
        if has_lyrics:
            matches = op.Equal(text, delimiter)
            split = op.ArgMax(op.Cast(matches, to=ir.DataType.INT64), axis=0, keepdims=1)
            caption = op.Slice(text, [0], split, [0])
            words = op.Slice(text, op.Add(split, [1]), op.Shape(text), [0])
        else:
            caption = text
        head = op.Gather(spaced, op.Slice(caption, [0], [1], [0]))
        joined = op.GreaterOrEqual(head, [0])
        first = op.Where(joined, head, encode(" "))
        rest = op.Slice(
            caption, op.Cast(joined, to=ir.DataType.INT64), op.Shape(caption), [0]
        )
        seconds = op.Div(op.Add(frames, [FPS - 1]), [FPS])
        starts = op.Gather(offsets[:-1].tolist(), seconds)
        ends = op.Gather(offsets[1:].tolist(), seconds)
        duration = op.Slice(digits, starts, ends, [0])

        def row(*items):
            return op.Unsqueeze(op.Concat(*items, axis=0), [0])

        user = (
            [lm_encode(user_head), words, lm_encode(user_tail.rstrip(" "))]
            if vocal else [lm_encode(middle.rstrip(" "))]
        )
        if has_lyrics:
            lyric_ids = row(encode(lyric_head), words, encode(lyric_tail))
        else:
            lyric_ids = op.Constant(value=ir.tensor(np.array([encode(lyric)], dtype=np.int64)))

        plan, end = after.split(f"duration: {max_seconds}", 1)
        prefix, suffix = prompt.split("CAPTION_SLOT", 1)
        metadata, tail = suffix.rsplit(f"duration: {max_seconds}", 1)
        return (
            row(
                lm_encode(before),
                caption,
                *user,
                first,
                rest,
                lm_encode(plan + "duration: "),
                duration,
                lm_encode(end),
            ),
            row(
                encode(prefix),
                caption,
                encode(metadata + "duration: "),
                duration,
                encode(tail),
            ),
            lyric_ids,
            *sample_inputs(op, frames),
        )

    return build


def _speech_processor(capacity, tokenizer, bpm, key, lyrics_language, score):
    # The caption occurs twice in the chat. Lyrics occur once. Reserve the
    # worst case so every admitted request fits the same position tables.
    lm, prompt, lyrics = conditions(
        "x", bpm, key, MAX_PLAN_SECONDS,
        language=lyrics_language, lyrics="x" if lyrics_language else None, score=score,
    )

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    available = capacity - count(lm) - 2
    prompt_limit = min(TEXT_POSITIONS - max(count(prompt), count(lyrics)), available // 4)
    if prompt_limit < (3 if lyrics_language else 1):
        raise ValueError("song conditions exceed the text or LM position tables. Shorten the score or increase --lm-positions")
    field = {"field": "input", "required": True, "forbidden": list(RESERVED)}
    segments = [field]
    if lyrics_language:
        segments.extend([{"literal": FIELD_SEPARATOR}, {**field, "field": "instructions"}])
    return {
        "max_input_tokens": prompt_limit,
        "max_output_units": min(MAX_PLAN_SECONDS * FPS, available - 2 * prompt_limit),
        "segments": segments,
    }


def _repetition_factors(
    op, recent, shape, *, offsets, penalty=REPETITION_PENALTY, window=REPETITION_WINDOW,
):
    """Count occurrences exactly and round each penalty power to FP32 once."""
    table = np.array([penalty ** i for i in range(window + 1)], np.float32)
    updates = op.Where(op.Less(offsets, [0]), [0], [1])
    counts = op.ScatterElements(
        op.Expand([0], shape), recent, updates, axis=-1, reduction="add",
    )
    return op.Gather(op.Constant(value=ir.tensor(table)), counts)


def _history(op, codes, index, window):
    """Keep the history shape fixed even while the first window fills."""
    offsets = op.Add(index, list(range(-window, 0)))
    # Never expose uninitialized suffix IDs to ScatterElements, even at index zero.
    recent = op.Where(op.Less(offsets, [0]), [0], op.Gather(codes, op.Max(offsets, [0])))
    return recent, offsets


def _history_factors(op, codes, index, width, *, shift=0, penalty=REPETITION_PENALTY, window=REPETITION_WINDOW):
    recent, offsets = _history(op, codes, index, window)
    if shift:
        recent = op.Add(recent, [shift])
    return _repetition_factors(op, recent, [width], offsets=offsets, penalty=penalty, window=window)


def _nucleus(op, scores, factors, *, block=False, k=TOP_K, p=0.95, temperature=1.0):
    """Shared single-row and block sampling, with the codebook on the last axis."""
    adjusted = scores if factors is None else op.Where(
        op.Greater(scores, 0.0), op.Div(scores, factors), op.Mul(scores, factors)
    )
    axis = 1 if block else 0
    top, ids = op.TopK(adjusted, [k], axis=axis, largest=1, sorted=1, _outputs=2)
    probs = op.Softmax(top if temperature == 1.0 else op.Div(top, temperature), axis=axis)
    cumulative = op.CumSum(probs, axis)

    def rank(threshold):
        return op.ArgMax(
            op.Cast(op.GreaterOrEqual(cumulative, threshold), to=ir.DataType.FLOAT),
            axis=axis,
            keepdims=1,
        )

    def pick(data, indices):
        if block:
            return op.GatherElements(data, indices, axis=axis)
        return op.Gather(data, indices)

    cutoff = rank(p)
    limit = pick(cumulative, cutoff)
    return ids, probs, cumulative, cutoff, limit


def _normalized(op, probs, cutoff, limit):
    return op.Where(op.LessOrEqual(list(range(TOP_K)), cutoff), op.Div(probs, limit), 0.0)


def write_verify_policy(out_dir, first_music, *, seed=42, request_draws=False, stops=(), until_stop=False):
    """Use two independent streams indexed by absolute output position."""
    if until_stop and not (request_draws and stops):
        raise ValueError("Stopping verification needs target stop rows and request draws")
    if not request_draws:
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        streams = rng.random((2, MAX_PLAN_SECONDS * FPS), dtype=np.float32)
    counts = (audio.I, [2])

    def decide(op, logits, codes, index, proposals, proposal_ids, proposal_probs,
               accept_draws=None, redraws=None, previous_counts=None):
        scores = op.Squeeze(logits, [0])
        if stops and not until_stop:
            scores = op.Slice(scores, [len(stops)], [len(stops) + CODE_COUNT], [1])
        rows = op.Shape(scores, start=0, end=1)
        row = op.Range(0, op.Squeeze(rows, [0]), 1)
        positions = op.Add(index, row)
        draft = op.Sub(proposals, [first_music])
        if until_stop:
            # Use the same compact negative IDs as the target and draft supports.
            for i, token in enumerate(stops):
                draft = op.Where(op.Equal(proposals, [token]), [i - len(stops)], draft)
        # Row r reads [r, r + window) from the padded prefix plus draft.
        # This drops r old codes and includes exactly the first r proposals.
        prefix, offsets = _history(op, codes, index, REPETITION_WINDOW)
        history = op.Concat(prefix, draft, axis=0)
        row = op.Unsqueeze(row, [1])
        offsets = op.Add(row, offsets)
        recent = op.Gather(history, op.Add(row, list(range(REPETITION_WINDOW))))
        if until_stop:
            recent = op.Add(recent, [len(stops)])
        factors = _repetition_factors(op, recent, op.Shape(scores), offsets=offsets)
        ids, probs, _, cutoff, limit = _nucleus(op, scores, factors, block=True)
        if until_stop:
            ids = op.Sub(ids, [len(stops)])
        sources = (accept_draws, redraws) if request_draws else tuple(
            op.Constant(value=ir.tensor(stream)) for stream in streams
        )
        accept, redraw = (op.Gather(stream, positions) for stream in sources)
        selected = onnx_verify.sampled_prefix(
            op, draft, proposal_ids, proposal_probs, ids, _normalized(op, probs, cutoff, limit), accept, redraw
        )
        if until_stop:
            # An accepted terminal supersedes the remaining proposals and
            # the bonus. Commit only the anchor and earlier music tokens.
            selected = onnx_verify.through_first(op, selected, op.Less(selected, [0]))
        keep = op.Shape(selected)
        updated = op.ScatterElements(codes, op.Slice(positions, [0], keep, [0]), selected)
        last = op.Gather(selected, [-1])
        cursor = op.Add(index, keep)
        token = op.Add(last, [first_music])
        done = op.Equal(cursor, op.Shape(codes))
        if until_stop:
            terminal = op.Less(last, [0])
            token = op.Where(terminal, op.Gather(list(stops), op.Min(last, [-1])), token)
            done = op.Or(done, terminal)
        # The target consumed the anchor plus accepted proposals. A terminal
        # replaces the next anchor and never enters either cache.
        result = (op.Unsqueeze(token, [0]), updated, cursor, keep, op.Sub(rows, keep), done, op.Not(done))
        if request_draws:
            # The final logits row is for correction or bonus sampling, never a proposal.
            delta = op.Concat([1], op.Shape(proposals), axis=0)
            return (*result, op.Add(previous_counts, delta))
        return result

    name = "sample_verify_policy" if request_draws else "verify_policy"
    if until_stop:
        name = "stop_verify_policy"
    audio._save_helper(out_dir, name, decide, {
        "logits": (audio.F, [1, "sequence", CODE_COUNT + len(stops)]),
        "codes": audio.IDS, "index": audio.COUNT,
        "proposals": (audio.I, ["draft"]),
        "proposal_ids": (audio.I, ["sequence", TOP_K]),
        "proposal_probs": (audio.F, ["sequence", TOP_K]),
        **({**_VERIFY_INPUTS, "counts": counts} if request_draws else {}),
    }, {
        "token": (audio.I, [1, 1]), "updated": audio.IDS, "cursor": audio.COUNT,
        "accepted_len": audio.COUNT, "rejected": audio.COUNT, "done": (audio.B, [1]), "active": (audio.B, [1]),
        **({"updated_counts": counts} if request_draws else {}),
    })


def _draw_token(op, ids, cumulative, limit, draws, index):
    threshold = op.Mul(op.Gather(draws, index), limit)
    rank = op.ArgMax(
        op.Cast(op.GreaterOrEqual(cumulative, threshold), to=ir.DataType.FLOAT),
        axis=0, keepdims=1,
    )
    return op.Gather(ids, rank)


def proposal_sampler(first_music, width, *, distribution=True, stops=()):
    if stops and width != CODE_COUNT + len(stops):
        raise ValueError(f"Expected {len(stops)} terminal rows followed by {CODE_COUNT} music rows, got {width}")

    def build(op, logits, codes, index, draws):
        scores = op.Reshape(logits, [-1])
        if width != CODE_COUNT and not stops:
            scores = op.Slice(scores, [first_music], [first_music + CODE_COUNT], [0])
        factors = _history_factors(op, codes, index, CODE_COUNT + len(stops), shift=len(stops))
        ids, probs, cumulative, cutoff, limit = _nucleus(op, scores, factors)
        selected = _draw_token(op, ids, cumulative, limit, draws, index)
        code = op.Sub(selected, [len(stops)]) if stops else selected
        token = op.Add(code, [first_music])
        if stops:
            token = op.Where(op.Less(code, [0]), op.Gather(list(stops), op.Min(code, [-1])), token)
        result = (op.Unsqueeze(token, [0]), op.ScatterElements(codes, index, code))
        if not distribution:
            return result
        if stops:
            ids = op.Sub(ids, [len(stops)])
        return (*result, ids, _normalized(op, probs, cutoff, limit))

    return build


def _sample(first_music, width):
    draw = proposal_sampler(first_music, width, distribution=False)

    def build(op, logits, codes, index, draws):
        return (
            *draw(op, logits, codes, index, draws),
            op.Less(op.Add(index, [1]), op.Shape(codes)),
            op.Equal(op.Add(index, [1]), op.Shape(codes)),
            op.Identity([1]),
        )

    return build


def codebook(tokenizer):
    first = tokenizer.token_to_id("<|00000|>")
    if first is None or any(
        tokenizer.token_to_id(f"<|{i:05d}|>") != first + i for i in range(CODE_COUNT)
    ):
        raise ValueError(
            "expected consecutive music tokens in the ACE-Music LM tokenizer"
        )
    return slice(first, first + CODE_COUNT)


def music_stops(tokenizer, first):
    ids = [tokenizer.token_to_id(marker) for marker in ("<|endoftext|>", "<|im_end|>")]
    if any(i is None or not 0 <= i < first for i in ids):
        raise ValueError("Expected endoftext and im_end token IDs before the music codebook")
    return tuple(sorted(set(ids)))


def _until_stop(first, stops):
    """Score terminal rows too, recording a sentinel outside the local codebook."""
    draw = proposal_sampler(first, CODE_COUNT + len(stops), distribution=False, stops=stops)

    def sample(op, logits, codes, index, draws):
        token, updated = draw(op, logits, codes, index, draws)
        terminal = op.Less(op.Squeeze(token, [0]), [first])
        done = op.Or(terminal, op.Equal(op.Add(index, [1]), op.Shape(codes)))
        return token, updated, op.Not(done), done, op.Identity([1])

    return sample


def _finished_row(op, codes):
    # A full budget has no negative entry. Append a terminal for that case.
    end = op.ArgMax(op.Cast(op.Less(op.Concat(codes, [-1], axis=0), [0]), to=ir.DataType.FLOAT),
                    axis=0, keepdims=1)
    return (op.Unsqueeze(op.Slice(codes, [0], end, [0]), [0]),)


def _write_policy(out_dir, first, width):
    return _policy_graph(out_dir, "token_policy", width, _sample(first, width))


def _policy_graph(out_dir, name, width, build):
    policy_inputs = {
        "logits": (audio.F, [1, 1, width]),
        "codes": audio.IDS,
        "index": audio.COUNT,
        "draws": (audio.F, ["frames"]),
    }
    policy_outputs = {
        "token": (audio.I, [1, 1]),
        "updated": audio.IDS,
        "active": (audio.B, [1]),
        "done": (audio.B, [1]),
        "accepted_len": audio.COUNT,
    }
    audio._save_helper(
        out_dir, name, build, policy_inputs, policy_outputs
    )
    return audio._component(name, policy_inputs, policy_outputs)


def _text_sampler(width, stop, *, im_end, end_of_text, score):
    """Sample text rows and include the closing delimiter in emitted IDs."""
    if any(i is None or not 0 <= i < width for i in (im_end, end_of_text)):
        raise ValueError("Use the LM tokenizer with valid plan, ABC and end tokens before the music rows")
    # The score is plain text. Planning must still be able to emit </think>
    # in the control range. Both stages share the same projection weights.
    limit_id = end_of_text if score else width
    if limit_id < 30 or not stop or any(i is None or not 0 <= i < limit_id for i in stop):
        raise ValueError(
            f"Check the LM tokenizer. The closing marker {stop} must be inside the eligible "
            f"vocabulary [0, {limit_id}) with at least 30 rows"
        )
    eos = [i for i in (im_end, end_of_text) if i < limit_id]

    def build(op, logits, codes, index, draws):
        factors = None
        scores = op.Reshape(logits, [-1])
        if score:
            scores = op.Slice(scores, [0], [limit_id], [0])
            factors = _history_factors(op, codes, index, limit_id, penalty=ABC_PENALTY, window=ABC_WINDOW)
        ids, _, cumulative, _, limit = _nucleus(
            op, scores, factors, k=30, p=0.9,
            temperature=0.7 if score else 1.0,
        )
        selected = _draw_token(op, ids, cumulative, limit, draws, index)
        updated = op.ScatterElements(codes, index, selected)
        cursor = op.Add(index, [1])
        done = op.Equal(cursor, op.Shape(codes))
        for token in eos:
            done = op.Or(done, op.Equal(selected, [token]))
        matched = op.Equal(selected, stop[-1:])
        for offset, token in enumerate(reversed(stop[:-1]), 1):
            pos = op.Sub(index, [offset])
            previous = op.Gather(codes, op.Max(pos, [0]))
            matched = op.And(matched, op.Equal(previous, [token]))
        if len(stop) > 1:
            matched = op.And(matched, op.GreaterOrEqual(cursor, [len(stop)]))
        done = op.Or(done, matched)
        return op.Unsqueeze(selected, [0]), updated, op.Not(done), done, op.Identity([1])

    return build


def _bind_prefix(out_dir, workflow, name, build, outputs):
    # Caller-supplied IDs are already model-ready. Bind them directly instead
    # of copying them through an identity graph during prompt preparation.
    sequence = workflow["state"]["sequence"]
    sequence["initializer"] = "request.input_ids"
    workflow["inputs"]["request.input_ids"]["contract"] = sequence["contract"]
    inputs = {"frames": audio.COUNT}
    audio._save_helper(out_dir, name, build, inputs, outputs)
    workflow["components"]["condition"] = audio._component(name, inputs, outputs)
    workflow["steps"][0] = audio._invoke(
        "condition", {"frames": "request.max_iterations"}, {k: k for k in outputs},
    )


def _text_workflows(out_dir, codes, tokenizer, seed):
    width = codebook(tokenizer).start
    path = out_dir / "text_coda.onnx"
    if not path.is_file():
        raise ValueError(f"{path} missing. Export --planning --only lm metadata together.")
    graph = onnx.load(path, load_external_data=False).graph
    if not any(v.name == "logits" and v.type.tensor_type.shape.dim[-1].dim_value == width
               for v in graph.output):
        raise ValueError(f"{path} must project the first {width} tokenizer rows. Re-export --planning --only lm metadata.")
    im_end = tokenizer.token_to_id("<|im_end|>")
    end_of_text = tokenizer.token_to_id("<|endoftext|>")
    for name, marker, budget in (("plan", "</think>", 1024), ("abc", "</abc>", 8192)):
        workflow = copy.deepcopy(codes)
        components = workflow["components"]
        del components["code_row"]
        del workflow["outputs"]["music_codes"]
        workflow["steps"] = workflow["steps"][:2]
        coda = components["lm_coda"]
        coda["implementation"]["artifact"] = path.name
        coda["ports"]["outputs"]["logits"]["shape"][-1] = width
        policy = components["token_policy"]
        policy["ports"]["inputs"]["logits"]["shape"][-1] = width
        policy["implementation"]["artifact"] = f"{name}_policy.onnx"
        stop = tokenizer.encode(marker, add_special_tokens=False).ids
        _policy_graph(out_dir, f"{name}_policy", width,
                      _text_sampler(width, stop, im_end=im_end, end_of_text=end_of_text, score=name == "abc"))

        def prepare(op, frames):
            draws = draws_for(seed, budget)
            length = op.Min(frames, [budget])
            return op.Slice(op.Constant(value=ir.tensor(draws)), [0], length, [0]), op.Expand([0], length)

        _bind_prefix(out_dir, workflow, f"{name}_prefix", prepare, {
            "draws": (audio.F, ["frames"]), "empty_codes": audio.IDS,
        })
        yield name, workflow, "lm_prelude"


def _resident_program(root, workflow):
    """Share sessions by component identity, keeping independent state per program."""
    program = copy.deepcopy(workflow)
    registry = root["components"]
    aliases = {}
    for key, component in program.pop("components").items():
        # The policy, prefix helper and tied text head occupy the same logical
        # slots as their music counterparts but have different graphs.
        alias = key if registry.get(key) == component else component["implementation"]["artifact"].removesuffix(".onnx")
        if registry.setdefault(alias, component) != component:
            raise ValueError(f"Conflicting resident component {alias}. Use distinct graph artifacts.")
        aliases[key] = alias

    def bind(steps):
        for step in steps:
            if step["kind"] == "invoke":
                step["component"] = aliases[step["component"]]
            elif step["kind"] == "loop":
                bind(step["steps"])

    bind(program["steps"])
    for group in program.get("serving", {}).get("state_service", {}).get("groups", {}).values():
        if "port_templates" in group["binding"]:
            group["binding"]["port_templates"] = {
                aliases[key]: ports for key, ports in group["binding"]["port_templates"].items()
            }
    return program


def _request_sampling_programs(out_dir, root, programs):
    """Bind caller-provided variates directly to the same policies and solver."""
    inputs = {"frames": audio.COUNT}
    outputs = {"empty_codes": audio.IDS}
    audio._save_helper(out_dir, "empty_codes", lambda op, n: (op.Expand([0], n),), inputs, outputs)
    root["components"]["empty_codes"] = audio._component("empty_codes", inputs, outputs)
    for name, workflow in {**programs, "planned": root}.items():
        program = copy.deepcopy({k: v for k, v in workflow.items() if k != "components"})
        first = program["steps"][0]
        ports = root["components"][first["component"]]["ports"]["outputs"]
        for port in sorted(first["outputs"].keys() - outputs.keys()):
            program["inputs"][port] = {
                "contract": ports[port], "role": {"kind": "opaque"},
                "source": {"kind": "application", "name": port},
            }
        program["steps"][0] = audio._invoke(
            "empty_codes", {"frames": "request.max_iterations"}, {"empty_codes": "empty_codes"}
        )
        yield "sample_" + name, program


_VERIFY_INPUTS = {name: (audio.F, ["frames"]) for name in ("accept_draws", "redraws")}


def _sample_codes(song, renderer, codes, publish_codes):
    """Publish local codebook indices before the shared renderer, including for DSpark."""
    boundary = len(song["steps"]) - len(renderer["steps"])
    if boundary <= 0 or song["steps"][boundary:] != renderer["steps"]:
        raise ValueError("Expected the planned song to end with the shared audio renderer")
    return {
        **song,
        "inputs": {k: v for k, v in song["inputs"].items() if k not in renderer["inputs"]},
        "state": {k: v for k, v in song["state"].items() if k not in renderer["state"]},
        "outputs": {
            **{k: v for k, v in song["outputs"].items() if k not in renderer["outputs"]},
            "music_codes": codes["outputs"]["music_codes"],
        },
        "steps": [*song["steps"][:boundary], *publish_codes],
    }


def _until_stop_program(out_dir, workflow, codes, tokenizer):
    first = codebook(tokenizer).start
    stops = music_stops(tokenizer, first)
    width = CODE_COUNT + len(stops)
    path = out_dir / "stop_coda.onnx"
    graph = onnx.load(path, load_external_data=False).graph
    if not any(v.name == "logits" and v.type.tensor_type.shape.dim[-1].dim_value == width
               for v in graph.output):
        raise ValueError(f"{path} must score {width} terminal and music rows. Re-export --planning --only lm metadata")
    _policy_graph(out_dir, "stop_policy", width, _until_stop(first, stops))
    audio._save_helper(out_dir, "finished_row", _finished_row,
                       {"codes": audio.IDS}, {"row": (audio.I, [1, "music_length"])})
    program = copy.deepcopy(codes)
    components = program["components"] = copy.deepcopy(workflow["components"])
    if "sample_verify_policy" in components:
        proposal = "stop_draft_propose.onnx"
        if not (out_dir / proposal).is_file():
            raise ValueError(f"Missing {proposal}. Re-export --planning --drafter with --only lm metadata")
        components["draft_propose"]["implementation"]["artifact"] = proposal
        write_verify_policy(out_dir, first, stops=stops, request_draws=True, until_stop=True)
        components["sample_verify_policy"]["implementation"]["artifact"] = "stop_verify_policy.onnx"
    else:
        components["lm_coda"]["implementation"]["artifact"] = "stop_coda.onnx"
        components["lm_coda"]["ports"]["outputs"]["logits"]["shape"][-1] = width
    components["code_row"]["implementation"]["artifact"] = "finished_row.onnx"
    components["token_policy"]["implementation"]["artifact"] = "stop_policy.onnx"
    components["token_policy"]["ports"]["inputs"]["logits"]["shape"][-1] = width
    for contract in (components["code_row"]["ports"]["outputs"]["row"], program["outputs"]["music_codes"]["contract"]):
        contract["shape"] = [1, "music_length"]
    return _resident_program(workflow, program)


def _planned_song(out_dir, root, seed, *, speculative=False):
    """Use a completed LM prefix and independent DiT token rows supplied by the caller."""
    workflow = copy.deepcopy(root)
    capacity = workflow["inputs"]["package.sequence_capacity"]["default"]
    # The music sampler starts one seed after the planning and score stages.
    samples = _song_inputs(min(capacity, MAX_PLAN_SECONDS * FPS), seed + 1, speculative=speculative)

    outputs = workflow["components"]["condition"]["ports"]["outputs"]
    for port in ("prompt_ids", "lyric_ids"):
        workflow["inputs"][port] = {
            "contract": outputs[port], "role": {"kind": "opaque"},
            "source": {"kind": "application", "name": port},
        }
    helper = "planned_draft_condition" if speculative else "planned_condition"
    _bind_prefix(out_dir, workflow, helper, samples, {
        "noise": audio.SONG, "draws": (audio.F, ["frames"]), "empty_codes": audio.IDS,
        **(_VERIFY_INPUTS if speculative else {}),
    })
    return workflow


def _bind_state_precision(groups, stage, graph):
    """Derive both ends of each recurrent state contract from the exported graph."""
    inputs = {v.name: v.type.tensor_type.elem_type for v in graph.input}
    outputs = {v.name: v.type.tensor_type.elem_type for v in graph.output}
    names = {onnx.TensorProto.FLOAT: "float32", onnx.TensorProto.FLOAT16: "float16",
             onnx.TensorProto.BFLOAT16: "bfloat16"}
    for group in groups.values():
        templates = group["binding"].get("port_templates", {})
        if group["binding"]["kind"] not in ("recurrent", "full_attention") or stage not in templates:
            continue
        bound = []
        for port in templates[stage]:
            by_type = {}
            for layer in port["layers"]["indices"]:
                source = port["input"].format(layer=layer)
                target = port["output"].format(layer=layer)
                dtype = inputs.get(source)
                if dtype not in names or outputs.get(target) != dtype:
                    raise ValueError(
                        f"{stage} requires matching floating state ports {source} and {target}. "
                        "Re-export LM graphs and metadata together."
                    )
                if group["binding"]["kind"] == "full_attention" and names[dtype] != port["contract"]["dtype"]:
                    raise ValueError(
                        f"{stage} cache {source} has {names[dtype]}, expected {port['contract']['dtype']} "
                        "to match the empty seed. Re-export LM graphs and metadata together."
                    )
                by_type.setdefault(names[dtype], []).append(layer)
            for dtype, indices in by_type.items():
                item = copy.deepcopy(port)
                item["layers"]["indices"] = indices
                item["contract"]["dtype"] = dtype
                bound.append(item)
        templates[stage] = bound


def _bind_lm_contracts(out_dir, groups, *, planning=False):
    """Bind recurrent precision and return the shared validated position capacity."""
    lengths = set()
    stages = ["lm_prelude", "lm_recurrent_block", "lm_coda"]
    if planning:
        stages.append("text_coda")
    for stage in stages:
        if not (out_dir / f"{stage}.onnx").is_file():
            raise ValueError(f"Missing {stage}.onnx in {out_dir}. Export all requested LM stages with --only lm metadata.")
        model = onnx.load(out_dir / f"{stage}.onnx", load_external_data=False)
        _bind_state_precision(groups, stage, model.graph)
        tables = {v.name: v for v in model.graph.initializer}
        required = ["rope_cos_cache", "rope_sin_cache"]
        if stage == "lm_prelude":
            required.append("loop.initial_state")
        for name in required:
            if name not in tables:
                raise ValueError(
                    f"{stage} lacks {name}. Re-export all LM stages together."
                )
            lengths.add(tables[name].dims[0])
    if len(lengths) != 1 or min(lengths) < 1:
        raise ValueError(
            f"LM position tables have incompatible lengths {sorted(lengths)}. Re-export all LM stages together."
        )
    return lengths.pop()


def write_package(
    snapshot,
    out_dir,
    source,
    *,
    bpm=104,
    lyrics_language=None,
    planning=False,
    score=None,
    key="C major",
    seed=42,
    steps=16,
    stream_first_frames=None,
    buffered_chunk_frames=None,
    stream_chunk_frames=None,
    stream_denoise_hops=1,
    stream_startup_hops=0,
    stream_reuse_first_window=False,
    stream_prevent_clipping=False,
    cache_encoders=False,
    group_denoising=False,
    draft_depth=None,
):
    if planning and seed == 2**64 - 1:
        raise ValueError("Choose --seed below 2**64 - 1 to reserve seed + 1 for music sampling")
    if not 0 <= seed < 2**64:
        raise ValueError("use an unsigned 64-bit seed for music sampling")
    path = snapshot / "dit/tokenizer/tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    lm = Tokenizer.from_file(str(snapshot / "lm/tokenizer.json"))
    first = codebook(lm).start
    coda = onnx.load(out_dir / "lm_coda.onnx", load_external_data=False)
    width = (
        next(v for v in coda.graph.output if v.name == "logits")
        .type.tensor_type.shape.dim[-1]
        .dim_value
    )
    if width not in (CODE_COUNT, lm.get_vocab_size()):
        raise ValueError(
            f"lm_coda has {width} logits, re-export the codebook or full vocabulary"
        )
    decoder = json.loads((snapshot / "decoder/config.json").read_text())
    if tokenizer.get_vocab(False) != lm.get_vocab(False):
        raise ValueError("caption BPE vocabularies must agree for both text towers")
    shutil.copyfile(path, out_dir / "tokenizer.json")
    package = yaml.safe_load(source)
    package["package"] = {
        "tokenizer": {
            "algorithm": "bpe",
            "vocab_size": tokenizer.get_vocab_size(),
            "byte_level": True,
            "artifacts": [{"location": "tokenizer.json"}],
        }
    }
    root = package["pipeline"]["workflow"]
    components = root["components"]
    components.update(
        audio.audio_models()
        | audio.audio_helpers(
            out_dir,
            codec_chunk=audio.buffered_window(decoder, buffered_chunk_frames),
            codec_overlap=decoder.get("chunk_overlap", 32),
            samples_per_frame=decoder.get("samples_per_latent", 1920),
            evaluations=steps,
        )
    )
    inputs = root["inputs"]
    capacity = _bind_lm_contracts(out_dir, root["serving"]["state_service"]["groups"], planning=planning)
    inputs["package.sequence_capacity"]["default"] = capacity
    program = audio.audio_workflow(steps, group_denoising=group_denoising)
    package["pipeline"]["additional_workflows"] = {"render_audio": program}
    for name in ("package.run", "package.solver_evaluations"):
        inputs[name] = program["inputs"][name]
    first_inputs = {"tokens": (audio.I, [1, "caption_length"]), "frames": audio.COUNT}
    first_outputs = {
        "prefix": (audio.I, [1, "sequence"]),
        "prompt_ids": (audio.I, [1, "prompt_seq"]),
        "lyric_ids": (audio.I, [1, "lyric_seq"]),
        "noise": audio.SONG,
        "draws": (audio.F, ["frames"]),
        "empty_codes": audio.IDS,
    }
    audio._save_helper(
        out_dir,
        "condition",
        _conditioning(tokenizer, bpm, key, seed, capacity, lyrics_language=lyrics_language,
                      score=score, lm_tokenizer=lm),
        first_inputs,
        first_outputs,
    )
    condition = audio._component("condition", first_inputs, first_outputs)
    condition["ports"]["inputs"]["tokens"] = inputs["request.input_ids"]["contract"]
    condition["ports"]["outputs"]["prefix"] = root["state"]["sequence"]["contract"]
    components["condition"] = condition
    components["lm_coda"]["ports"]["outputs"]["logits"]["shape"][-1] = width
    component = _write_policy(out_dir, first, width)
    component["ports"]["inputs"]["logits"] = components["lm_coda"]["ports"]["outputs"][
        "logits"
    ]
    for name in ("token", "active", "done", "accepted_len"):
        contract = component["ports"]["outputs"][name]
        contract["shape"] = ["batch", *contract["shape"][1:]]
        contract["batch_layout"] = {"kind": "request_aligned", "axis": 0}
    components["token_policy"] = component
    (loop,) = root["steps"]
    loop["iteration"] = {
        "value": "sample.index",
        "contract": audio._contract(audio.COUNT),
    }
    root["state"]["music_codes"] = audio._state(audio.IDS, "empty_codes")
    root["state"].update(program["state"])
    output = program["outputs"]["audio"]
    root["outputs"]["audio"] = {
        **output,
        "media": dict(
            output["media"],
            container="wav",
            encoding="pcm_s16_le",
            prevent_clipping=True,
        ),
    }
    root["steps"] = [
        audio._invoke(
            "condition",
            {"tokens": "request.input_ids", "frames": "request.max_iterations"},
            {k: k for k in first_outputs},
        ),
        loop,
        *program["steps"],
    ]
    if draft_depth is not None:
        stops = music_stops(lm, first) if planning else ()
        write_verify_policy(out_dir, first, seed=seed, stops=stops)
        if planning:
            write_verify_policy(out_dir, first, request_draws=True, stops=stops)
    if planning:
        shutil.copyfile(snapshot / "lm/tokenizer.json", out_dir / "lm_tokenizer.json")
    _publish_variants(
        out_dir,
        package,
        program,
        decoder,
        stream_first_frames,
        buffered_chunk_frames=buffered_chunk_frames,
        stream_chunk_frames=stream_chunk_frames,
        stream_denoise_hops=stream_denoise_hops,
        stream_startup_hops=stream_startup_hops,
        stream_reuse_first_window=stream_reuse_first_window,
        stream_prevent_clipping=stream_prevent_clipping,
        cache_encoders=cache_encoders,
        draft_depth=draft_depth,
        text_variants=(lm, seed) if planning else None,
        speech_processor=_speech_processor(capacity, lm, bpm, key, lyrics_language, score)
        if lyrics_language is not None or score is not None else None,
    )


def _continuation(out_dir, codes):
    """Keep a fixed score plan while each named turn advances its own budget."""
    program = copy.deepcopy(codes)
    condition, loop, pack, _ = program["steps"]
    inputs = program["inputs"]
    components = program["components"]
    state = program["state"]
    inputs["request.frames"] = {
        "role": {"kind": "opaque"},
        "source": {"kind": "application", "name": "total_frames"},
        "contract": audio._contract(audio.COUNT),
    }
    inputs["request.offset"] = {
        **inputs["request.frames"],
        "source": {"kind": "application", "name": "draw_offset"},
        "required": False,
        "default": 0,
    }
    inputs["package.zero"] = {
        **inputs["request.offset"],
        "source": {"kind": "literal"},
    }
    condition["inputs"]["frames"] = "request.frames"
    for group in program["serving"]["state_service"]["groups"].values():
        # The continuation variant supports independent score takes. Preserve
        # any explicit restriction and the group's recovery dependencies.
        group.setdefault("recovery", {}).setdefault("branch_access", "allowed")
        for templates in group["binding"]["port_templates"].values():
            for port in templates:
                port.update(scope="session", release_boundary="session")

    # The next LM input, cache groups and index refer to one committed step.
    # Keep the original caption and planned frame count with the checkpoint.
    keys = {"caption_key": "request.input_ids", "frames_key": "request.frames"}
    program.setdefault("manifest", {})["session_input_cells"] = list(keys)
    for cell, name in keys.items():
        state[cell] = {
            **audio._state(audio.COUNT, name),
            "contract": inputs[name]["contract"],
        }
        loop["carried"].append({"cell": cell, "next": name})
    # Keep the private full-size carry distinct from the published prefix row.
    state["score"] = state.pop("music_codes")
    for carry in loop["carried"]:
        if carry["cell"] == "music_codes":
            carry["cell"] = "score"
    state["cursor"] = audio._state(audio.COUNT, "package.zero")
    loop["carried"].append({"cell": "cursor", "next": "next.cursor"})
    for cell in state.values():
        cell["scope"] = "session"
    loop.pop("iteration")
    policy = next(
        step for step in loop["steps"] if step.get("component") == "token_policy"
    )
    policy["inputs"].update(codes="score", index="cursor", draws="segment.draws")

    def helper(name, build, ports, results):
        audio._save_helper(out_dir, name, build, ports, results)
        components[name] = audio._component(name, ports, results)

    def rotate(op, draws, offset):
        size = op.Shape(draws)
        indices = op.Range(0, op.Squeeze(size, [0]), 1)
        return (op.Gather(draws, op.Mod(op.Add(indices, op.Mod(offset, size)), size)),)

    draws = (audio.F, ["frames"])
    helper(
        "select_draws",
        rotate,
        {"draws": draws, "offset": audio.COUNT},
        {"selected": draws},
    )
    program["steps"].insert(
        1,
        audio._invoke(
            "select_draws",
            {"draws": "draws", "offset": "request.offset"},
            {"selected": "segment.draws"},
        ),
    )
    helper(
        "advance_cursor",
        lambda op, index: (op.Add(index, [1]),),
        {"index": audio.COUNT},
        {"next_index": audio.COUNT},
    )
    loop["steps"].insert(
        -1,
        audio._invoke(
            "advance_cursor", {"index": "cursor"}, {"next_index": "next.cursor"}
        ),
    )

    # Never expose the unfilled suffix of the preallocated score.
    helper(
        "score_prefix",
        lambda op, codes, index: (op.Unsqueeze(op.Slice(codes, [0], index, [0]), [0]),),
        {"codes": audio.IDS, "index": audio.COUNT},
        {"row": (audio.I, [1, "generated"])},
    )
    pack.update(component="score_prefix", inputs={"codes": "score", "index": "cursor"})
    del components["code_row"]
    contract = program["outputs"]["music_codes"]["contract"]
    contract["shape"] = [1, "generated"]
    components["score_prefix"]["ports"]["outputs"]["row"] = contract
    return program


def _weight_ranges(path):
    """Read tensor descriptors, never the external payloads."""
    if not path.is_file():
        return None
    model = onnx.load(path, load_external_data=False)
    ranges = []
    inline = 0
    for tensor in model.graph.initializer:
        size = (math.prod(tensor.dims) * ir.DataType(tensor.data_type).bitwidth + 7) // 8
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            inline += size
            continue
        fields = {item.key: item.value for item in tensor.external_data}
        start = int(fields.get("offset", 0))
        ranges.append((path.parent / fields["location"], start, start + size))
    ranges.append((path, 0, inline))
    return ranges


def _unique_weight_bytes(ranges):
    """Tied heads can be proper subranges of a shared embedding table."""
    total = 0
    previous = None
    end = 0
    for path, start, stop in sorted(ranges):
        if previous != path:
            previous, end = path, 0
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def _publish_variants(
    out_dir,
    package,
    program,
    decoder,
    stream_first_frames=None,
    *,
    buffered_chunk_frames=None,
    stream_chunk_frames=None,
    stream_denoise_hops=1,
    stream_startup_hops=0,
    stream_reuse_first_window=False,
    stream_prevent_clipping=False,
    cache_encoders=False,
    draft_depth=None,
    speech_processor=None,
    text_variants=None,
):
    """Keep one copy of every model graph and vary only the orchestration."""
    root = package["pipeline"]["workflow"]
    condition, loop, *_ = root["steps"]
    inputs, components = root["inputs"], root["components"]
    render_graphs = set(audio.audio_models()) | set(audio.audio_helpers())
    row = (audio.I, [1, "frames"])
    audio._save_helper(
        out_dir,
        "code_row",
        lambda op, codes: (op.Unsqueeze(codes, [0]),),
        {"codes": audio.IDS},
        {"row": row},
    )
    pack = audio._component("code_row", {"codes": audio.IDS}, {"row": row})
    row_contract = {
        **audio._contract(row),
        "batch_layout": {"kind": "request_aligned", "axis": 0},
    }
    pack["ports"]["outputs"]["row"] = row_contract
    publish_codes = [
        audio._invoke("code_row", {"codes": "music_codes"}, {"row": "final.codes"}),
        {
            "kind": "emit",
            "value": "final.codes",
            "output": "music_codes",
            "mode": "replace",
        },
    ]
    codes = {
        **root,
        "components": {k: v for k, v in components.items() if k not in render_graphs}
        | {"code_row": pack},
        "inputs": {k: v for k, v in inputs.items() if k not in program["inputs"]},
        "state": {k: v for k, v in root["state"].items() if k not in program["state"]},
        "outputs": {
            "tokens": root["outputs"]["tokens"],
            "music_codes": {
                "contract": row_contract,
                "role": "tensor",
                "stage": "pre_adapter",
            },
        },
        "steps": [condition, loop, *publish_codes],
    }
    # Recover the requested duration from the actual code row. This prevents
    # a caller's token budget from truncating a cached score or its noise.
    unpack_inputs = {"row": row}
    unpack_outputs = {"codes": audio.IDS, "frames": audio.COUNT}

    def unpack(op, row):
        return op.Squeeze(row, [0]), op.Shape(row, start=1)

    audio._save_helper(out_dir, "unpack_codes", unpack, unpack_inputs, unpack_outputs)
    split = audio._component("unpack_codes", unpack_inputs, unpack_outputs)
    split["ports"]["inputs"]["row"] = row_contract
    render = {
        **program,
        "components": {
            k: v
            for k, v in components.items()
            if k in render_graphs or k == "condition"
        }
        | {"unpack_codes": split},
        "inputs": {
            "request.input_ids": inputs["request.input_ids"],
            "request.codes": {
                "contract": row_contract,
                "role": {"kind": "opaque"},
                "source": {"kind": "application", "name": "music_codes"},
            },
            "package.run": inputs["package.run"],
            "package.solver_evaluations": inputs["package.solver_evaluations"],
        },
        "outputs": {"audio": root["outputs"]["audio"]},
        "steps": [
            audio._invoke(
                "unpack_codes",
                {"row": "request.codes"},
                {"codes": "music_codes", "frames": "render.frames"},
            ),
            {**condition, "inputs": {**condition["inputs"], "frames": "render.frames"}},
            *program["steps"],
        ],
    }

    pcm = program["outputs"]["audio"]
    stream = {
        **root,
        "outputs": {
            **root["outputs"],
            "audio": {**pcm, "media": {**pcm["media"], "delivery": "streaming"}},
        },
    }
    if stream_prevent_clipping:
        stream["outputs"]["audio"]["media"]["prevent_clipping"] = True
    audio.pipeline_windows(
        stream, out_dir, decoder, stream_first_frames,
        stream_chunk=stream_chunk_frames, denoise_hops=stream_denoise_hops,
        startup=stream_startup_hops, buffered_chunk=buffered_chunk_frames,
        reuse_first=stream_reuse_first_window,
    )
    learned = set(audio.audio_models()) | {
        "lm_prelude",
        "lm_recurrent_block",
        "lm_coda",
    }
    ranges = {}

    def weight_ranges(component):
        path = out_dir / component["implementation"]["artifact"]
        if path not in ranges:
            ranges[path] = _weight_ranges(path)
        return ranges[path]
    # Text-only HTTP requests have no application tensor for the render entry.
    abi = "onnx-genai.text-assembly"
    artifact = "speech_processor.json"
    capacity = inputs["package.sequence_capacity"]["default"]
    prompt_limit = min(1024, capacity // 4)
    processor = speech_processor or {
        "max_input_tokens": max(1, prompt_limit),
        "max_output_units": max(
            1, min(MAX_PLAN_SECONDS * FPS, capacity - prompt_limit - 256)
        ),
        "segments": [{"field": "input"}],
    }
    (out_dir / artifact).write_text(json.dumps(processor, indent=2), encoding="utf-8")
    variants = {}
    entries = [
        ("generate", root, "lm_prelude"),
        ("codes", codes, "lm_prelude"),
        ("render", render, "dit_step"),
        ("stream", stream, "lm_prelude"),
        ("continue_codes", _continuation(out_dir, codes), "lm_prelude"),
    ]
    planning_programs = {}
    if text_variants is not None:
        text_entries = list(_text_workflows(out_dir, codes, *text_variants))
        entries.extend(text_entries)
        learned.add("text_coda")

        def add_planned(name, workflow, entry):
            programs = {
                key: _resident_program(workflow, spec) for key, spec, _ in text_entries
            }
            programs.update(_request_sampling_programs(out_dir, workflow, programs))
            workflow["components"]["code_row"] = pack
            programs["sample_codes"] = _sample_codes(programs["sample_planned"], program, codes, publish_codes)
            programs["render_audio"] = program
            if (out_dir / "stop_coda.onnx").is_file():
                programs["sample_until_stop"] = _until_stop_program(
                    out_dir, workflow, programs["sample_codes"], text_variants[0]
                )
                learned.update(("stop_coda", "stop_draft_propose"))
            workflow.setdefault("manifest", {})["resident_programs"] = list(programs)
            planning_programs[name] = programs
            entries.append((name, workflow, entry))

        add_planned("planned", _planned_song(out_dir, root, text_variants[1]), "lm_prelude")
    if draft_depth is not None:
        if __package__:
            from . import ace_music_speculative
        else:
            import ace_music_speculative
        draft_root = root
        if text_variants is not None:
            tokenizer = text_variants[0]
            first = codebook(tokenizer).start
            skip = len(music_stops(tokenizer, first))
            width = CODE_COUNT + skip
            for stage in ("prefill_coda", "verify_coda"):
                component = ace_music_speculative._component(out_dir, stage)
                if component["ports"]["outputs"]["logits"]["shape"][-1] != width:
                    raise ValueError(f"{stage} must score {width} rows. Re-export --planning --drafter with --only lm metadata")

            def fixed_prefill(op, logits, codes, index, draws):
                scores = op.Slice(logits, [skip], [width], [2])
                return _sample(first, CODE_COUNT)(op, scores, codes, index, draws)

            _policy_graph(out_dir, "fixed_prefill_policy", width, fixed_prefill)
            policy = ace_music_speculative._component(out_dir, "fixed_prefill_policy")
            draft_root = {**root, "components": {**root["components"], "token_policy": policy}}
        speculative = ace_music_speculative.workflow(out_dir, draft_root, draft_depth)
        entries.append(("dspark", speculative, "prefill_prelude"))
        if text_variants is not None:
            planned = _planned_song(out_dir, draft_root, text_variants[1], speculative=True)
            draft_song = ace_music_speculative.workflow(
                out_dir, planned, draft_depth, policy="sample_verify_policy"
            )
            add_planned("planned_dspark", draft_song, "prefill_prelude")
        for key, component in speculative["components"].items():
            if key.startswith(("prefill_", "verify_", "draft_")):
                learned.add(key)
    for name, workflow, entry in entries:
        filename = "inference_metadata.yaml" if name == "generate" else f"{name}.yaml"
        doc = (
            package
            if name == "generate"
            else {**package, "pipeline": {"workflow": workflow}}
        )
        if name in planning_programs:
            doc["pipeline"]["additional_workflows"] = planning_programs[name]
        if name in ("plan", "abc") or name in planning_programs:
            doc["package"] = {"tokenizer": {
                **package["package"]["tokenizer"],
                "vocab_size": text_variants[0].get_vocab_size(),
                "artifacts": [{"location": "lm_tokenizer.json"}],
            }}
        if name in ("generate", "stream", "dspark"):
            adapter = {
                "implementation": {
                    "kind": "adapter",
                    "abi": abi,
                    "version": "1",
                    "artifact": artifact,
                },
                "contract": {"id": abi, "version": "1"},
            }
            manifest = workflow.get("manifest", {})
            workflow = {
                **workflow,
                "manifest": {
                    **manifest,
                    "adapter_abis": {**manifest.get("adapter_abis", {}), abi: "1"},
                },
                "components": {
                    **workflow["components"],
                    "speech_text_assembly": adapter,
                },
            }
            doc = {**doc, "pipeline": {**doc["pipeline"], "workflow": workflow}}
            if name == "generate":
                # Select either delivery mode on one resident component set.
                # Only the window helpers differ between the two schedules.
                shared = {
                    **stream,
                    "manifest": {**workflow["manifest"], **stream["manifest"]},
                }

                def resident(entry, workflow=workflow):
                    named = {**entry}
                    workflow["components"].update(named.pop("components"))
                    named["manifest"] = {
                        **workflow["manifest"],
                        **entry.get("manifest", {}),
                    }
                    return named

                doc["pipeline"]["additional_workflows"] = {
                    "render_audio": {**program, "manifest": workflow["manifest"]},
                    "stream_audio": resident(shared),
                    "codes": resident(codes),
                    "render": resident(render),
                }
                workflow["manifest"] = {
                    **workflow["manifest"],
                    "streaming_program": "stream_audio",
                    "resident_programs": ["codes", "render", "render_audio"],
                }
        # Each program certifies only the components it actually runs.
        # A shared registry can contain graphs unused by a resident program.
        programs = {name: workflow}
        if name == "generate":
            programs.update(doc["pipeline"]["additional_workflows"])
        for mode, spec in programs.items():
            manifest = dict(spec.get("manifest", {}))
            if mode in ("generate", "stream", "stream_audio", "codes"):
                manifest["prefill_cache_components"] = [
                    "lm_prelude",
                    "lm_recurrent_block",
                    "lm_coda",
                ]
            if cache_encoders and mode in (
                "generate",
                "stream",
                "stream_audio",
                "render",
                "render_audio",
            ):
                manifest["exact_cache_components"] = [
                    "prompt_encoder",
                    "lyrics_encoder",
                ]
            if manifest:
                spec["manifest"] = manifest
        weights = [
            weight_ranges(workflow["components"][key])
            for key in learned.intersection(workflow["components"])
        ]
        hardware = dict(package["hardware_requirements"])
        if all(group is not None for group in weights):
            hardware["weight_memory_mb"] = _unique_weight_bytes(
                span for group in weights for span in group
            ) / 2**20
        else:
            # Metadata-only fixtures need not have the learned graphs.
            hardware.pop("weight_memory_mb", None)
        doc = {**doc, "hardware_requirements": hardware}
        (out_dir / filename).write_text(json.dumps(doc, indent=2), encoding="utf-8")
        variants[name] = {
            # The default Host session selects by provider before loading the
            # workflow. Per-graph placement remains a choice of its caller.
            "ep": "CPUExecutionProvider",
            "variant_directory": ".",
            "executor_info": {
                "nxrt": {
                    "model_file": workflow["components"][entry]["implementation"]["artifact"],
                    "inference_metadata": filename,
                }
            },
        }
    manifest = {
        "schema_version": "1.0",
        "components": {"model": {"component_name": "model", "variants": variants}},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
