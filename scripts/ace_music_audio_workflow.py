"""Author the windowed ACE-Music audio program using portable ONNX and workflow IR."""

import numpy as np
import onnx
import onnx_ir as ir
from onnxscript import GraphBuilder

if __package__:
    from . import export_precision
    from .onnx_projections import OPSET
else:
    import export_precision
    from onnx_projections import OPSET

LATENT_WIDTH = 128
AUDIO_RATE_HZ = 48_000
CHANNELS = 2
WINDOW = 768
HOP = 512
OVERLAP = WINDOW - HOP
REDO = 16
SOLVER_EVALUATIONS = 16


def solver_schedule(evaluations):
    """Uniform-grid AB3 with midpoint startup, in descending flow time."""
    if evaluations < 2:
        raise ValueError("AB3 midpoint startup requires at least two evaluations")
    dt = 1.0 / (evaluations - 1)
    rows = [[1.0, -dt / 2, 0, 0, 1], [1.0 - dt / 2, -dt, dt / 2, 0, 0]]
    for i in range(1, evaluations - 1):
        weights = (1.5, -0.5, 0) if i == 1 else (23 / 12, -16 / 12, 5 / 12)
        rows.append([1 - i * dt, *(-dt * w for w in weights), 1])
    return np.asarray(rows, dtype=np.float32)


I = "int64"
F = "float32"
B = "bool"
COUNT = (I, [1])
IDS = (I, ["frames"])
SONG = (F, ["frames", LATENT_WIDTH])
WINDOW_ROWS = (F, ["window_frames", LATENT_WIDTH])
WINDOW_IDS = (I, ["window_frames"])
SOLVER = (F, [3, "window_frames", LATENT_WIDTH])
MASK = (B, ["window_frames", 1])
WEIGHTS = (F, [3])
TIME = (F, [1])
PCM = (F, [1, CHANNELS, "samples"])
DTYPES = {I: ir.DataType.INT64, F: ir.DataType.FLOAT, B: ir.DataType.BOOL}


def _window_count(op, frames, first, hop, startup, early_hop):
    remaining = op.Max([0], op.Sub(frames, [first]))
    count = [1]
    if startup:
        early = op.Min(remaining, [startup * early_hop])
        count = op.Add(count, op.Div(op.Add(early, [early_hop - 1]), [early_hop]))
        remaining = op.Sub(remaining, early)
    return op.Where(
        op.Greater(frames, [0]),
        op.Add(count, op.Div(op.Add(remaining, [hop - 1]), [hop])),
        [0],
    )


def _plan(op, noise, codec_first, codec_hop, window=WINDOW, hop=HOP, startup=0, startup_codec_hop=None):
    frames = op.Shape(noise, start=0, end=1)
    # The denoiser always advances once per codec hop during startup.
    # The codec only needs a second stride when its window also grows.
    count = _window_count(op, frames, window, hop, startup, startup_codec_hop or codec_hop)
    chunks = _window_count(
        op, frames, codec_first, codec_hop, startup if startup_codec_hop is not None else 0, startup_codec_hop
    )
    return op.ConstantOfShape(op.Shape(noise)), count, chunks


def _window_limit(op, index, first, hop, startup, early_hop):
    early = op.Min(index, [startup])
    offset = op.Add(op.Mul(early, [early_hop]), op.Mul(op.Sub(index, early), [hop]))
    return op.Add(offset, [first])


def _open_window(
    op, codes, noise, song, index, window=WINDOW, hop=HOP, first=None,
    startup=0, early_hop=None,
):
    if startup:
        # Choose the width before clipping the end so a short final pass
        # keeps the same overlap and redo suffix as a full pass.
        limit = _window_limit(op, index, first, hop, startup, early_hop)
        width = op.Where(op.Greater(index, [startup]), [window], [window - hop + early_hop])
        start = op.Max([0], op.Sub(limit, width))
        end = op.Min(op.Shape(codes), limit)
    elif first is None or first == window:
        start = op.Mul(index, [hop])
        end = op.Min(op.Shape(codes), op.Add(start, [window]))
    else:
        # Only the first pass is short. Subsequent passes keep the full
        # left context and advance by the decoder's regular hop.
        limit = op.Add(op.Mul(index, [hop]), [first])
        start = op.Max([0], op.Sub(limit, [window]))
        end = op.Min(op.Shape(codes), limit)
    window_noise = op.Slice(noise, start, end, [0])
    previous = op.Slice(song, start, end, [0])
    zeros = op.ConstantOfShape(op.Shape(window_noise))
    state = op.Concat(
        *(op.Unsqueeze(x, [0]) for x in (window_noise, zeros, zeros)), axis=0
    )
    rows = op.Range(op.Squeeze(start, [0]), op.Squeeze(end, [0]), 1)
    locked = op.Where(op.Equal(index, [0]), [0], [window - hop - REDO])
    mask = op.Unsqueeze(op.Less(op.Sub(rows, start), locked), [1])
    return op.Slice(codes, start, end, [0]), window_noise, previous, rows, mask, state


def _predict_input(op, state, reference, noise, mask, index, evaluations):
    schedule = op.Constant(value=ir.tensor(solver_schedule(evaluations)))
    row = op.Gather(schedule, op.Squeeze(index, [0]))
    time = op.Slice(row, [0], [1], [0])
    weights = op.Slice(row, [1], [4], [0])
    advance = op.Cast(op.Gather(row, 4), to=ir.DataType.BOOL)
    value = op.Where(
        mask,
        op.Add(op.Mul(op.Sub(1.0, time), reference), op.Mul(time, noise)),
        op.Gather(state, 0),
    )
    return value, time, weights, advance


def _advance_solver(op, state, velocity, weights, advance):
    value, prev, older = (op.Gather(state, i) for i in range(3))
    current_w, prev_w, older_w = (op.Gather(weights, i) for i in range(3))
    delta = op.Add(
        op.Add(op.Mul(current_w, velocity), op.Mul(prev_w, prev)),
        op.Mul(older_w, older),
    )
    return (
        op.Concat(
            *(
                op.Unsqueeze(x, [0])
                for x in (
                    op.Add(value, delta),
                    op.Where(advance, velocity, prev),
                    op.Where(advance, prev, older),
                )
            ),
            axis=0,
        ),
    )


def _commit_window(op, song, state, reference, rows, mask):
    values = op.Where(mask, reference, op.Gather(state, 0))
    return (op.ScatterND(song, op.Unsqueeze(rows, [1]), values),)


def _codec_window(op, song, index, chunk, overlap, samples_per_frame, first=None, startup=0):
    hop = chunk - overlap
    frames = op.Shape(song, start=0, end=1)
    if startup:
        limit = _window_limit(op, index, first, hop, startup, first - overlap)
        width = op.Where(op.Greater(index, [startup]), [chunk], [first])
        # Previous publication ends one stride and half an overlap before limit.
        trim = op.Sub(width, [overlap - overlap // 2])
    else:
        width, trim = [chunk], [hop + overlap // 2]
    last = op.Max([0], op.Sub(frames, width))
    if first is None or first == chunk:
        start = op.Min(last, op.Mul(index, [hop]))
        end = op.Min(frames, op.Add(start, [chunk]))
        stable = op.Where(op.Equal(start, last), end, op.Sub(end, [overlap // 2]))
        previous = op.Where(
            op.Equal(index, [0]),
            [0],
            op.Add(op.Mul(op.Sub(index, [1]), [hop]), [chunk - overlap // 2]),
        )
    else:
        # A short song can have two windows starting at zero. Only the
        # window reaching the true end may publish its right overlap.
        if not startup:
            limit = op.Add(op.Mul(index, [hop]), [first])
        start = op.Min(last, op.Max([0], op.Sub(limit, width)))
        end = op.Min(frames, limit)
        stable = op.Where(op.Equal(end, frames), end, op.Sub(end, [overlap // 2]))
        previous = op.Where(
            op.Equal(index, [0]), [0], op.Sub(limit, trim)
        )
    latent = op.Unsqueeze(op.Slice(song, start, end, [0]), [0])
    pcm_start = op.Mul(op.Sub(previous, start), [samples_per_frame])
    pcm_end = op.Mul(op.Sub(stable, start), [samples_per_frame])
    return latent, pcm_start, pcm_end


def _trim_pcm(op, pcm, start, end):
    return (op.Slice(pcm, start, end, [2]),)


def _helper_specs(codec_chunk, codec_overlap, samples_per_frame, evaluations):
    return {
        "audio_plan": (
            lambda op, noise: _plan(
                op, noise, codec_chunk, codec_chunk - codec_overlap
            ),
            {"noise": SONG},
            {"initial": SONG, "windows": COUNT, "chunks": COUNT},
        ),
        "open_denoise_window": (
            _open_window,
            {"codes": IDS, "noise": SONG, "song": SONG, "index": COUNT},
            {
                "codes_window": WINDOW_IDS,
                "noise_window": WINDOW_ROWS,
                "reference": WINDOW_ROWS,
                "rows": WINDOW_IDS,
                "mask": MASK,
                "seed": SOLVER,
            },
        ),
        "flow_input": (
            lambda op, *args: _predict_input(op, *args, evaluations),
            {
                "state": SOLVER,
                "reference": WINDOW_ROWS,
                "noise": WINDOW_ROWS,
                "mask": MASK,
                "index": COUNT,
            },
            {
                "value": WINDOW_ROWS,
                "time": TIME,
                "weights": WEIGHTS,
                "advance": (B, []),
            },
        ),
        "flow_update": (
            _advance_solver,
            {
                "state": SOLVER,
                "velocity": WINDOW_ROWS,
                "weights": WEIGHTS,
                "advance": (B, []),
            },
            {"next_state": SOLVER},
        ),
        "commit_denoise_window": (
            _commit_window,
            {
                "song": SONG,
                "state": SOLVER,
                "reference": WINDOW_ROWS,
                "rows": WINDOW_IDS,
                "mask": MASK,
            },
            {"next_song": SONG},
        ),
        "open_codec_window": (
            lambda op, song, index: _codec_window(
                op, song, index, codec_chunk, codec_overlap, samples_per_frame
            ),
            {"song": SONG, "index": COUNT},
            {
                "latent": (F, [1, "codec_frames", LATENT_WIDTH]),
                "start": COUNT,
                "end": COUNT,
            },
        ),
        "trim_codec_output": (
            _trim_pcm,
            {"pcm": PCM, "start": COUNT, "end": COUNT},
            {"chunk": (F, [1, CHANNELS, "chunk_samples"])},
        ),
    }


def _contract(spec):
    dtype, shape = spec
    return {"dtype": dtype, "shape": shape}


def _artifact(name, textproto):
    return f"{name}.onnx.textproto" if textproto else f"{name}.onnx"


def _component(name, inputs, outputs, *, textproto=False):
    return {
        "implementation": {"kind": "onnx", "artifact": _artifact(name, textproto)},
        "ports": {
            "inputs": {k: _contract(v) for k, v in inputs.items()},
            "outputs": {k: _contract(v) for k, v in outputs.items()},
        },
    }


def _save_helper(out_dir, name, build, inputs, outputs, *, textproto=False):
    g = ir.Graph([], [], nodes=[], opset_imports={"": OPSET}, name=name)
    builder = GraphBuilder(g)
    args = [
        builder.input(port, dtype=DTYPES[dtype], shape=shape)
        for port, (dtype, shape) in inputs.items()
    ]
    values = build(builder.op, *args)
    for (port, (dtype, shape)), value in zip(outputs.items(), values, strict=True):
        value.type = ir.TensorType(DTYPES[dtype])
        value.shape = ir.Shape(shape)
        builder.add_output(value, port)
    model = ir.Model(g, ir_version=14)
    if not textproto:
        export_precision.check_model(model, name)
    proto = ir.serde.serialize_model(model)
    onnx.checker.check_model(proto, full_check=True)
    # export-precision: checked above before protobuf validation, or a text fixture
    onnx.save(
        proto,
        out_dir / _artifact(name, textproto),
        format="textproto" if textproto else "protobuf",
    )


def _invoke(name, inputs, outputs):
    return {"kind": "invoke", "component": name, "inputs": inputs, "outputs": outputs}


def _loop(name, limit, steps, carried=(), *, locality_group=None):
    iteration = {"value": name, "contract": _contract(COUNT)}
    if locality_group:
        iteration["locality_group"] = locality_group
    return {
        "kind": "loop",
        "continue_when": "package.run",
        "max_iterations": limit,
        "iteration": iteration,
        "carried": list(carried),
        "steps": steps,
    }


def _state(spec, initializer):
    return {
        "contract": _contract(spec),
        "scope": "invocation",
        "initializer": initializer,
        "recurrence": {"kind": "invariant"},
    }


def audio_workflow(evaluations=SOLVER_EVALUATIONS, *, group_denoising=False):
    """Return a named workflow that accepts codebook IDs and explicit flow noise."""

    def app(name, spec):
        return {
            "role": {"kind": "opaque"},
            "source": {"kind": "application", "name": name},
            "contract": _contract(spec),
        }

    def literal(spec, value):
        return {
            "role": {"kind": "opaque"},
            "source": {"kind": "literal"},
            "contract": _contract(spec),
            "required": False,
            "default": value,
        }

    return {
        "inputs": {
            "prompt_ids": app("prompt_ids", (I, [1, "prompt_seq"])),
            "lyric_ids": app("lyric_ids", (I, [1, "lyric_seq"])),
            "music_codes": app("music_codes", IDS),
            "noise": app("noise", SONG),
            "package.run": literal((B, []), True),
            "package.solver_evaluations": literal(COUNT, evaluations),
        },
        "outputs": {
            "audio": {
                "contract": _contract(PCM),
                "role": "audio",
                "stage": "pre_adapter",
                "media": {
                    "container": "raw",
                    "encoding": "pcm_f32_le",
                    "sample_rate_hz": AUDIO_RATE_HZ,
                    "channels": CHANNELS,
                    "delivery": "buffered",
                },
            },
        },
        "state": {
            "song": _state(SONG, "plan.initial"),
            # Window extents vary across outer iterations but are invariant inside one solver run.
            "solver": _state((F, [3, "Any", LATENT_WIDTH]), "window.seed"),
        },
        "steps": [
            _invoke(
                "prompt_encoder", {"input_ids": "prompt_ids"}, {"hidden": "text.prompt"}
            ),
            _invoke(
                "lyrics_encoder", {"input_ids": "lyric_ids"}, {"hidden": "text.lyrics"}
            ),
            _invoke(
                "audio_plan",
                {"noise": "noise"},
                {
                    "initial": "plan.initial",
                    "windows": "plan.windows",
                    "chunks": "plan.chunks",
                },
            ),
            _loop(
                "window.index",
                "plan.windows",
                [
                    _invoke(
                        "open_denoise_window",
                        {
                            "codes": "music_codes",
                            "noise": "noise",
                            "song": "song",
                            "index": "window.index",
                        },
                        {
                            "codes_window": "window.codes",
                            "noise_window": "window.noise",
                            "reference": "window.reference",
                            "rows": "window.rows",
                            "mask": "window.mask",
                            "seed": "window.seed",
                        },
                    ),
                    _invoke(
                        "dit_prepare",
                        {
                            "prompt_h": "text.prompt",
                            "lyric_h": "text.lyrics",
                            "music_tokens": "window.codes",
                        },
                        {
                            "prefix_h": "condition.prefix",
                            "static_tail": "condition.tail",
                            "music_h": "condition.music",
                        },
                    ),
                    _loop(
                        "flow.index",
                        "package.solver_evaluations",
                        [
                            _invoke(
                                "flow_input",
                                {
                                    "state": "solver",
                                    "reference": "window.reference",
                                    "noise": "window.noise",
                                    "mask": "window.mask",
                                    "index": "flow.index",
                                },
                                {
                                    "value": "flow.value",
                                    "time": "flow.time",
                                    "weights": "flow.weights",
                                    "advance": "flow.advance",
                                },
                            ),
                            _invoke(
                                "dit_step",
                                {
                                    "value": "flow.value",
                                    "time": "flow.time",
                                    "prefix_h": "condition.prefix",
                                    "static_tail": "condition.tail",
                                    "music_h": "condition.music",
                                },
                                {"velocity": "flow.velocity"},
                            ),
                            _invoke(
                                "flow_update",
                                {
                                    "state": "solver",
                                    "velocity": "flow.velocity",
                                    "weights": "flow.weights",
                                    "advance": "flow.advance",
                                },
                                {"next_state": "flow.next"},
                            ),
                        ],
                        [{"cell": "solver", "next": "flow.next"}],
                        locality_group="denoise" if group_denoising else None,
                    ),
                    _invoke(
                        "commit_denoise_window",
                        {
                            "song": "song",
                            "state": "solver",
                            "reference": "window.reference",
                            "rows": "window.rows",
                            "mask": "window.mask",
                        },
                        {"next_song": "window.next"},
                    ),
                ],
                [{"cell": "song", "next": "window.next"}],
            ),
            _loop(
                "codec.index",
                "plan.chunks",
                [
                    _invoke(
                        "open_codec_window",
                        {"song": "song", "index": "codec.index"},
                        {
                            "latent": "codec.latent",
                            "start": "codec.start",
                            "end": "codec.end",
                        },
                    ),
                    _invoke(
                        "audio_decoder",
                        {"latent": "codec.latent"},
                        {"pcm": "codec.pcm"},
                    ),
                    _invoke(
                        "trim_codec_output",
                        {
                            "pcm": "codec.pcm",
                            "start": "codec.start",
                            "end": "codec.end",
                        },
                        {"chunk": "codec.chunk"},
                    ),
                    {
                        "kind": "emit",
                        "value": "codec.chunk",
                        "output": "audio",
                        "mode": "append",
                        "axis": 2,
                    },
                ],
            ),
        ],
    }


def audio_helpers(
    out_dir=None,
    *,
    codec_chunk=128,
    codec_overlap=32,
    samples_per_frame=1920,
    evaluations=SOLVER_EVALUATIONS,
    textproto=False,
):
    if not 0 <= codec_overlap < codec_chunk or samples_per_frame <= 0:
        raise ValueError(
            "Decoder requires a positive chunk and samples per frame, with overlap smaller than the chunk"
        )
    if evaluations < 2:
        raise ValueError("AB3 needs at least two evaluations")
    specs = _helper_specs(codec_chunk, codec_overlap, samples_per_frame, evaluations)
    if out_dir is not None:
        for name, (build, inputs, outputs) in specs.items():
            _save_helper(out_dir, name, build, inputs, outputs, textproto=textproto)
    return {
        name: _component(name, inputs, outputs, textproto=textproto)
        for name, (_, inputs, outputs) in specs.items()
    }


def audio_models(*, textproto=False):
    """Port contracts for the five checkpoint-backed audio components."""
    prompt = (F, [1, "prompt_seq", 1024])
    lyrics = (F, [1, "lyric_seq", 1024])
    condition = {
        "prefix_h": (F, [1, "prefix_len", 2048]),
        "static_tail": (F, ["frames", 6144]),
        "music_h": (F, ["frames", 2048]),
    }
    return {
        "prompt_encoder": _component(
            "prompt_encoder",
            {"input_ids": (I, [1, "prompt_seq"])},
            {"hidden": prompt},
            textproto=textproto,
        ),
        "lyrics_encoder": _component(
            "lyrics_encoder",
            {"input_ids": (I, [1, "lyric_seq"])},
            {"hidden": lyrics},
            textproto=textproto,
        ),
        "dit_prepare": _component(
            "dit_prepare",
            {"prompt_h": prompt, "lyric_h": lyrics, "music_tokens": IDS},
            condition,
            textproto=textproto,
        ),
        "dit_step": _component(
            "dit_step",
            {"value": SONG, "time": TIME, **condition},
            {"velocity": SONG},
            textproto=textproto,
        ),
        "audio_decoder": _component(
            "audio_decoder",
            {"latent": (F, [1, "frames", LATENT_WIDTH])},
            {"pcm": PCM},
            textproto=textproto,
        ),
    }


def buffered_window(decoder, requested):
    chunk = decoder.get("chunk_frames", 128) if requested is None else requested
    overlap = decoder.get("chunk_overlap", 32)
    samples = decoder.get("samples_per_latent", 1920)
    if samples <= 0 or overlap < 0:
        raise ValueError("Decoder requires positive samples_per_latent and nonnegative chunk_overlap")
    if not overlap < chunk <= (2**63 - 1) // samples:
        raise ValueError(
            f"--buffered-chunk-frames must exceed overlap {overlap} and fit INT64 sample offsets, got {chunk}"
        )
    return chunk


def stream_geometry(decoder, first_chunk, stream_chunk=None, denoise_hops=1, startup=0, reuse_first=False):
    capacity = decoder.get("chunk_frames", 128)
    overlap = decoder.get("chunk_overlap", 32)
    chunk = capacity if stream_chunk is None else stream_chunk
    if not overlap < chunk <= capacity:
        raise ValueError(
            f"--stream-chunk-frames must exceed decoder overlap {overlap} "
            f"and be at most {capacity}, got {chunk}"
        )
    # Start up to one overlap earlier while retaining at least half a hop
    # of fresh context. Explicit schedules keep their requested geometry.
    first = first_chunk
    if first is None:
        first = chunk - min(overlap, (chunk - overlap) // 2)
    if not overlap < first <= chunk:
        raise ValueError(
            f"--stream-first-frames must exceed decoder overlap {overlap} "
            f"and be at most {chunk}, got {first}"
        )
    # Keep the same left context and redo tail as the one-hop schedule.
    # A later DiT pass can release several whole decoder hops together.
    max_hops = (WINDOW - REDO - overlap) // (chunk - overlap)
    if not 1 <= denoise_hops <= max_hops:
        raise ValueError(
            f"--stream-denoise-hops must be in 1..{max_hops} for chunk {chunk}, "
            f"overlap {overlap} and DiT capacity {WINDOW}, got {denoise_hops}"
        )
    startup_stride = (first if reuse_first else chunk) - overlap
    if not 0 <= startup <= (2**63 - 1 - first - REDO) // startup_stride:
        raise ValueError(
            f"--stream-startup-hops must be nonnegative and fit INT64 frame offsets, got {startup}"
        )
    if reuse_first and (not startup or first == chunk):
        raise ValueError(
            "--stream-reuse-first-window requires positive --stream-startup-hops "
            f"and a shorter first window, got {startup} hops, first {first}, chunk {chunk}"
        )
    if startup and denoise_hops == 1 and not reuse_first:
        raise ValueError("--stream-startup-hops requires --stream-denoise-hops greater than 1")
    return chunk, overlap, first, denoise_hops * (chunk - overlap)


def pipeline_windows(
    stream, out_dir, decoder, first_chunk=None, *, stream_chunk=None, denoise_hops=1, startup=0,
    buffered_chunk=None, reuse_first=False,
):
    """Keep a short first release, then publish whole codec hops from each pass."""
    import copy

    chunk, overlap, first, denoise_hop = stream_geometry(
        decoder, first_chunk, stream_chunk, denoise_hops, startup, reuse_first
    )
    hop = chunk - overlap
    early_hop = first - overlap if reuse_first else hop
    window = denoise_hop + overlap + REDO
    condition, source, prompt, lyrics, plan, denoise, codec = copy.deepcopy(
        stream["steps"]
    )
    stream["steps"] = [condition, prompt, lyrics, plan, source, denoise, codec]
    stream["components"] = dict(stream["components"])
    samples = decoder.get("samples_per_latent", 1920)
    specs = _helper_specs(chunk, overlap, samples, SOLVER_EVALUATIONS)
    helpers = [
        (
            plan,
            lambda op, noise: _plan(
                op, noise, first, hop, first + REDO, denoise_hop, startup,
                startup_codec_hop=early_hop if reuse_first else None,
            ),
        ),
        (
            denoise["steps"][0],
            lambda op, *args: _open_window(op, *args, window, denoise_hop, first + REDO, startup, early_hop),
        ),
    ]
    # Only identical schedules can reuse the buffered slicing helper.
    if first != chunk or chunk != buffered_window(decoder, buffered_chunk):
        helpers.append(
            (
                codec["steps"][0],
                lambda op, *args: _codec_window(
                    op, *args, chunk, overlap, samples, first, startup if reuse_first else 0
                ),
            )
        )
    for step, build in helpers:
        name = step["component"]
        _, inputs, outputs = specs[name]
        artifact = "stream_" + name
        _save_helper(out_dir, artifact, build, inputs, outputs)
        step["component"] = artifact
        del stream["components"][name]
        stream["components"][artifact] = _component(artifact, inputs, outputs)
    stream["manifest"] = {
        **stream.get("manifest", {}),
        "window_edges": [
            {
                "cell": "music_codes",
                "first": first + REDO,
                "stride": denoise_hop,
                "hold_back": REDO,
                "inputs": [
                    "plan.windows",
                    "package.run",
                    "package.solver_evaluations",
                    "plan.initial",
                    "text.prompt",
                    "text.lyrics",
                    "noise",
                ],
            },
            {
                "cell": "song",
                "first": first,
                "stride": hop,
                "hold_back": 0,
                "inputs": ["plan.chunks", "package.run"],
            },
        ],
    }
    if startup:
        denoiser, decoder_edge = stream["manifest"]["window_edges"]
        denoiser["startup"] = {"advances": startup, "stride": early_hop}
        if reuse_first:
            decoder_edge["startup"] = dict(denoiser["startup"])
