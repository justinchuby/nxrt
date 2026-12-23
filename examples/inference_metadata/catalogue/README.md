# Inference-metadata model catalogue

These **config-only examples** of `pipeline.workflow` parse and pass
`nxrt_metadata::validate_metadata`. Examples 1–26 reference illustrative
`*.onnx.textproto` graphs. Example 27 preserves the binary `*.onnx` paths
from an exported package. The catalogue omits graph files, tokenizers and
weights. See the [execution evidence](../evidence/README.md) for runtime checks.

The schema has no generic model-name or model-source field. Identity and intended
provenance are therefore stated here and in YAML comments rather than invented as
non-schema keys.

Catalogue review checks ownership, not whether model data is present: component
paths and names are package-local, and shapes, layouts and state are typed model
data. The interpreter follows the declared steps; ONNX handles tensor math.
Hosted bindings and adapters identify reusable, versioned capabilities. Media
format belongs on the corresponding output rather than in a per-model extension.
The optional DSpark declaration illustrates a capability hint, not an instruction
to dispatch or proof that the runtime implements it.

| # | Example | Distinguishing contract |
|---|---|---|
| 1 | [Gemma 4 text decoder](01-gemma4-text-decoder.yaml) | Separate full- and sliding-attention KV groups |
| 2 | [Cosmos3 Edge rollout](02-cosmos3-edge-rollout.yaml) | Observation/action step with session-persistent world state |
| 3 | [Qwen3.5 VLM](03-qwen3_5-vlm.yaml) | Vision encoder → projector/embedding → decoder |
| 4 | [Whisper](04-whisper-encoder-decoder.yaml) | Audio encoder → cross-attending decoder |
| 5 | [Wav2Vec2 CTC](05-wav2vec2-ctc.yaml) | Encoder-only logits plus CTC decoding profile |
| 6 | [PersonaPlex](06-personaplex-full-duplex.yaml) | Full-duplex step with independent dialogue/codec state |
| 7 | [Stable Diffusion](07-stable-diffusion-text-to-image.yaml) | Text-conditioned denoising loop → image decoder |
| 8 | [Qwen Image Edit](08-qwen-image-edit.yaml) | Image-conditioned denoising loop |
| 9 | [CogVideoX](09-cogvideox-text-to-video.yaml) | Temporal latent loop → video output |
| 10 | [LoRA selection](10-lora-adapter-selection.yaml) | Request-aligned adapter segments/counts/scales |
| 11 | [Speculative decoding](11-speculative-proposer-verifier.yaml) | Explicit proposer → verifier dataflow |
| 12 | [ESM-2](12-esm2-protein-encoder.yaml) | Protein encoder, no persistent state |
| 13 | [ProtBert](13-protbert-protein-encoder.yaml) | Protein encoder, no persistent state |
| 14 | [WeatherNext rollout](14-weathernext-rollout.yaml) | Session-persistent atmospheric state |
| 15 | [Windowed attention](15-windowed-attention.yaml) | Stateless local attention vs stateful streaming window |
| 16 | [Linear attention](16-linear-attention-recurrent.yaml) | `recurrent` + `replace`, no `sequence_axis` |
| 17 | [Causal convolution](17-causal-convolution-recurrent.yaml) | Separate accumulator/history recurrent groups |
| 18 | [Static cache](18-static-cache-indexed-scatter.yaml) | Fixed capacity, logical lengths, indexed scatter |
| 19 | [Operator ABI comparison](19-operator-abi-comparison.yaml) | Graph-visible operator/port distinctions |
| 20 | [Qwen3.5 hybrid speculative decode](20-qwen3_5-hybrid-speculative-decoding.yaml) | Full-attention KV plus linear/conv replacement state with atomic rollback |
| 21 | [Shared-prefix pixel flow](21-shared-prefix-pixel-flow.yaml) | Alternating CFG branches read frozen prefix state across a flow-matching loop |
| 22 | [Qwen3 chained speculative decode](22-qwen3-chained-speculative-decoding.yaml) | Token-embedding chain with typed hidden/KV recurrence and mapped vocabulary |
| 23 | [Gemma 4 E2B decoder](23-gemma4-e2b-decoder.yaml) | Dense hybrid full/sliding KV with heterogeneous global/local head widths and shared owners |
| 24 | [Gemma 4 E2B assistant](24-gemma4-e2b-assistant-speculative.yaml) | Cacheless read-only merged shared-KV drafter with a folded chained carry and graph-internal centroid pruning |
| 25 | [Gemma 4 26B-A4B MoE decoder](25-gemma4-26b-a4b-moe-decoder.yaml) | Sparse MoE (128 routed + 1 shared) with hybrid attention and heterogeneous global/local KV head count and width |
| 26 | [ACE-Music V1 Flash streaming design](26-ace-music-v1-flash.yaml) | Looped Qwen3.5 transformer (shared recurrent block × 2 passes with per-pass hybrid full KV / GatedDeltaNet SSM / causal conv), `depth_1` variant, optional DSpark block extension, nested 16-step DiT flow loop → streaming 48 kHz stereo audio |
| 27 | [ACE-Music V1 Flash caption to audio](27-ace-music-v1-flash-caption-to-audio.yaml) | Packaged tokenizer → instrumental conditioning → graph-owned sampling over 32,768 codes → 8-step DiT → buffered 48 kHz stereo WAV |

## ACE-Music V1 Flash

[Example 27](27-ace-music-v1-flash-caption-to-audio.yaml) records the original
2,048-position export, formatted as YAML. Add `--lm-positions 2048` to the
command below to reproduce that capacity. The root workflow
takes a text request. The `token_policy.onnx` graph applies repetition penalties,
TopK and TopP and feeds the selected token back into the LM. The named
`render_audio` workflow accepts previously generated codes. The exporter also provides
[`continue_codes`](../../../docs/genai/AUTHORING_GUIDE.md) to checkpoint
a partial score and branch on the same engine.

Run the ACE-Music Native CPU tests against the checked-in
[TextFormat fixtures](../../../tests/fixtures/onnx_genai_workflows/README.md#ace-music-fixtures):

```shell
cargo test -p nxrt-engine --test ace_music_v1_flash_e2e
```

The [miniature package](../../../crates/nxrt-engine/tests/fixtures/ace-music)
uses a byte tokenizer, the exported token policy and weight-free ONNX graphs.
It covers caption-to-WAV generation, resident and split rendering, streaming
across multiple windows, and checkpoint resume and fork. The Rust tests need
no downloaded weights, Python environment or package path. Regenerate the
package with `python scripts/build_ace_music_package_fixture.py` after changing
the catalogue or variant publisher.

To build and run a full package with a
local ACE-Music V1 Flash snapshot and Mobius installed, use

```shell
python scripts/convert_ace_music_v1_flash_mobius_opset29.py --snapshot "$SNAPSHOT" --output-dir "$MODEL" --allow-fp32 "ACE state and PCM contracts" --steps 8 --seed 42 --bpm 104 --key "C major"
cargo run --release -p nxrt-engine --no-default-features --example ace_music_v1_flash_render -- "$MODEL" "Warm jazzy piano and brushed drums" 64 out.wav
```

For the official affine checkpoint, add `--affine-lm "$SNAPSHOT/lm-mlx-4bit"`
to the converter command. Keep the original `lm/config.json`, tokenizer and
loop directory in the snapshot. The converter reads the 4-bit directory’s
config and SafeTensors file directly. The embedding and both output heads
reference ranges of the same packed table. Drift fuses row selection and
projection with decoding. Unaligned immutable inputs use resident staging.
The resulting opset-29 package runs without an MLX runtime.

The ONNX graphs reference the package-local `lm.safetensors`, `loop.safetensors`,
`dit.safetensors` and `decoder.safetensors` directly. Keep these files beside
the graphs when moving the package. All variants share them.

To generate the plan and ABC score from the model, add `--planning`
and `--lm-positions 24576` at export. The `plan` and `abc` variants
share a text projection that reads the rows before the music codebook
in the original embedding. The ABC sampler excludes IDs starting at
`<|endoftext|>` before applying penalties and top-k. Planning retains
control tokens so it can emit `</think>`. Re-export planning metadata
to regenerate the policy graphs. The `planned` variant takes the completed
chat as prompt tokens plus two int64 application tensors `prompt_ids`
and `lyric_ids` of shape `[1, length]` for the DiT. Its output budget
counts music frames. All three variants use `lm_tokenizer.json` for
the LM. Use `tokenizer.json` for the two DiT inputs.

```shell
cargo build --release -p nxrt-engine --no-default-features --example run_workflow_package
python scripts/run_ace_music_planned.py "$MODEL" "A gentle solo piano waltz" out
```

The reference runner opens `planned` once. Its named `plan` and `abc`
workflows share the prelude, recurrent block and text projection sessions.
The root then uses the same prelude and recurrent block for music tokens.
Native CPU is the default. For a plugin with mapped weight support, append
`--mapped-plugin PROVIDER LIBRARY`, e.g.
`--mapped-plugin ml_drift:metal "$DRIFT_PLUGIN"`.
It writes the generated plan, score, raw tensors, stage timings and
`song.wav` under the output directory. It uses the score header to
resolve the tempo, key and metre. Supply `--lyrics lyrics.txt` and
`--lyrics-language en` for vocals. This path rejects incomplete stages
and uses the exported seed by default. Each program starts with its own
empty KV, convolution and recurrent state.

Pass `--seed 20261128` to change the seed without exporting new graphs.
The `sample_plan`, `sample_abc` and `sample_planned` named programs take
a float32 `draws` vector with one uniform draw per requested token.
The last program also takes standard normal `noise` of shape
`[frames, latent_width]`. The runner reads the width from metadata and uses
seed + 1 for the music stage. Both paths share policy and model sessions.

Export with both `--planning` and `--drafter DIR` to include
`planned_dspark`. Pass `--dspark` to the runner or benchmark to use it.
Planning and score generation stay autoregressive. The music stage
verifies draft blocks and commits the accepted prefix of each state.
The workflow emits `verification_counts`, two int64 values for the number
of rounds and the total proposals including discarded suffixes.
The runner reports `music_verification` in `timing.json` and in each
benchmark sample. Its `acceptance` counts committed music proposals divided
by all proposals, excluding a terminal token from the numerator.
Its `codes_per_round` includes the correction or bonus code and excludes
the first code sampled during prefill. Undefined ratios are JSON null.

For the ACE-Music reference workload, export with `--planning --steps 15
--lm-positions 24576`. Use the published ten-song `suite-v2.json` or the
[four-song suite-v3.json](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/acemusic/profile/suite-v3.json)
with matching `examples.json`. The runner checks the prompts, seeds and order
against the selected suite digest before loading the model. It records the
version and digest in `results.json` and updates the file after each song.
Reusing scores requires the same suite.

```shell
python scripts/benchmark_ace_music.py "$MODEL" "$SUITE" "$EXAMPLES" out/ten --mapped-plugin ml_drift:metal "$DRIFT_PLUGIN"
```

Both the benchmark and single-song runner accept `--component-plugins routes.json`
as an alternative to `--mapped-plugin`. Use a trusted deployment file in the
[workflow runner format](../../../crates/nxrt-engine/examples/run_workflow_package.rs).
The benchmark records its absolute path and SHA-256 in the report. Keep it
unchanged throughout the run. A fixed decoder profile must match every call,
including short songs. For example, a 64-frame profile works with
`--buffered-chunk-frames 64` when each song contains at least 64 codes.
For unrestricted lengths use a decoder that accepts dynamic shapes.

The benchmark runs sequential whole songs in one process and uses the
reference model-selected duration by default. Use `--fixed-duration` to
compare against the length in the plan. The first request includes model
loading. Per-song `generation_seconds` ends when the worker returns the
complete PCM file. Per-song `wall_seconds` includes WAV writing. The overall
wall timer also includes the spectrum checks.

The summary divides total audio seconds by total generation seconds for
`realtime` and reports the inverse as `rtf`. For the
[ACE profile](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/PROFILE.md)
single-request metric, `mean_rtf` gives each song equal weight and
`single_request_realtime` is its reciprocal. Sample standard deviations for
duration, completion time and RTF are null until two songs finish.
Stage rates use the worker's
active run time. The music rate is available when sampling and rendering
are separate. Buffered results do not measure streaming first-audio latency.
The report records external weight types, stage times, raw PCM peak and RMS,
silent blocks and the fraction of spectral energy above 12 kHz in the WAV.
These diagnostics cannot establish perceptual quality. The runner uses the
package sampling algorithms and random streams, so equal seeds across
backends need not produce identical scores or durations.

For a controlled comparison, add `--scores-from out/ten` and choose a new
output directory. The benchmark checks the completed suite, seeds, song
order and retokenized music prompts. It reuses only the plan and ABC text.
Each request generates fresh codes and audio. Compare runs with the same
`timing_scope` and duration policy. Replay reports `score_to_pcm` and skips
planning and ABC generation. A complete run reports `caption_to_pcm`.
The DSpark summary divides accepted proposals by all proposals and generated
music codes after prefill by all verification rounds. Stop tokens contribute
to the round count and produce no audio.

The target LM uses FP16 attention and KV state for prefill, decode and
verification. Only the current Q/K/V rows and the attention result cross
the precision boundary. Re-export the LM and metadata together so the
empty seed matches the cache. The recurrent accumulator stays FP32.
The lower precision can change a seeded song.

To let the LM end a song, export with `--planning --only lm metadata`
in an existing audio package. Pass `--until-stop --seed 42` to
`run_ace_music_planned.py`. For DSpark,
include `--drafter PATH` when exporting the LM and metadata, then combine
`--dspark` and `--until-stop`. Fixed and variable lengths share target
graphs and a single `draft_features` transformer. Fixed-length proposals
score only music rows. The `stop_draft_propose` head also scores terminal
rows from the same safetensors file. With model-selected duration the
target can end the song during prefill,
correction or bonus sampling, or by accepting a proposed terminal.
The verifier discards everything after the first accepted terminal.
Verification throughput excludes the terminal token.
The plan duration conditions the song. The `sample_until_stop` program
scores both terminal rows alongside the music codebook and stops at the
first end token, 600 seconds, or the remaining context limit. Only local
codes before the end token go to
`render_audio`. A stop before the first code raises an empty-song error.
The runner reports the conditioning length, budget, actual length and
termination reason. The single-song runner defaults to the planned length.

For buffered rendering, `--buffered-chunk-frames 256` at metadata export
keeps the checkpoint overlap and reduces repeated codec work at the cost
of larger activations. The default follows the decoder configuration.
Streaming retains its own first window and chunk size.

To measure music generation and audio rendering separately, add
`--split-stages` to the benchmark or `--split-stages --seed 42` to
`run_ace_music_planned.py`. Both `planned` and `planned_dspark` expose
`sample_codes` and `render_audio` on the same resident components.
The runner passes the single row in `codes/music_codes.bin` to the renderer
as a flat vector of local indices. LM token IDs belong to a different
vocabulary. Replay `render.json` with the same variant to reuse the codes,
prompt, lyrics and noise. Split wall time includes the file handoff.

For lyrics with a fixed plan, add `--lyrics-language en` (or another lowercase language
code) at export. Send the caption in `input` and lyrics in `instructions`
to the speech endpoint. Both fields are required in this mode. For
instrumentals with section labels use `--lyrics-language zxx`. The LM
gets `[Instrumental]` and the DiT receives the supplied labels. Direct
text callers bypassing speech assembly must serialize
`caption<|im_end|>lyrics` and exclude control tags from both fields.
Optionally pass `--abc-file score.abc` to include a fixed ABC score.
The plan, score and seed are configured at export. Allow space for
both the song and text with `--lm-positions 24576` for long inputs.

With the default instrumental export, open the directory with
`Engine::from_dir`, pass a plain single-line
caption as `GeneratePrompt::Text` and set `max_new_tokens` to the number
of music frames (25 per second). Use 4,500 frames for three minutes.
The formatted prompt and frames share 8,192 LM positions by default.
To change the position tables, export `--only lm metadata --lm-positions 17048`
for up to 600 seconds plus a 2,048-position prompt. Metadata-only export reads
the actual table sizes and rejects inconsistent stages. The default workflow builds the instrumental conditions, samples
music codes, runs the windowed solver and decodes stereo audio. Read
`tokens` and `audio` from `run_generation_outputs` and use `encode_audio_output`
for buffered 48 kHz PCM16 WAV. Both channels share one gain if peaks exceed
full scale. The float output retains the original amplitude.

The converter fixes the instrumental plan with `--bpm`, `--key`, `--seed`
and `--steps` (default 16). Rebuild just the workflow graphs and metadata with
`--only metadata` to change these values. This also accepts an existing
full-vocabulary LM. Re-export the LM to restrict the projection to music codes.

The [package variants](../../../docs/genai/AUTHORING_GUIDE.md#sharing-graphs-and-weights-between-execution-modes)
select full generation, reusable codes, rendering or raw PCM output via
`EngineConfig::package_variant`. See the [Native round-trip test](../../../crates/nxrt-engine/tests/ace_music_v1_flash_e2e.rs)
for moving a code row between engines. Newly exported default packages can
also keep one worker resident for all modes. Select `codes` or `render` with
`run_named_generation_outputs` for plain text captions, or request `stream: true` with raw PCM on
the same speech model ID used for WAV. The stream runs the LM, denoiser
and decoder concurrently over stable prefixes.

For callers with their own conditioning, `run_named_pipeline_outputs` still
accepts `render_audio` with single-row DiT `prompt_ids` and `lyric_ids`,
zero-based `music_codes` and float32 `noise` of shape `[frames, 128]`.

## Shared-prefix alternating branches

The shared-prefix example is architecture-neutral. An understanding component
advances conditional and unconditional state groups once. Generation components
then bind those groups with `access: read_only`, so alternating CFG branches can
reuse the frozen prefixes without pretending that discarded graph outputs are
state transitions. The same pattern applies to unified any-to-any architectures
whose later stages consume, but must not advance, state produced by an earlier
stage. Conditional and unconditional prefixes may have different sequence
lengths. The workflow derives resolution-aware initial noise from semantic
seed/width/height inputs, while retaining an optional caller-supplied latent
for controlled parity runs, and clamps the final image to its declared range.

A 49 GB mixed-precision production package exercised this exact metadata
pattern on H200 for text prefill, 512x512 text-to-image, and reference-image
editing: <https://huggingface.co/justinchuby/sensenova-u1.5-8b-mot-onnx-canonical>.

## Qwen3.5 hybrid state and speculative decoding

Qwen3.5-style hybrid decoders do not have one homogeneous cache. The example
declares three target-owned groups:

- attention KV is sequence-growing `full_attention` state with `update: append`;
- the linear-attention accumulator is fixed-size `recurrent` state with
  `update: replace` and no `sequence_axis`;
- causal-convolution history is another fixed-size `recurrent` replacement
  group because it has different shape and graph ports.

For a proposal of at most four positions, `speculative.rollback_state` names
every affected target state cell. Each group declares `rollback_positions: 4`,
and `cascade` makes the three groups one atomic rollback unit. Rejecting a suffix
therefore truncates the attention KV to the accepted length, but it **cannot**
slice either replacement tensor: the runtime must restore a per-prefix snapshot
or restore the pre-proposal snapshot and replay the accepted prefix. The
metadata declares that both strategies are legal through the rollback and
snapshot capabilities; it does not choose one.

The example uses an independent proposer whose state is recomputed from
committed tokens. A persistent draft model must declare its own KV, linear, and
convolution groups and add those cells to `rollback_state` as well. Mutable
target recurrent state must not be listed in `shared_state` merely to save
memory: it is shareable only when proposer and target genuinely use the same
graph-visible state ABI and the whole shared group obeys the same rollback
bound.

## Attention/operator ABI matrix

| Case | Graph-visible metadata fact | Runtime-private choice |
|---|---|---|
| ONNX `TensorScatter` / indexed scatter | State group declares `update.kind: indexed_scatter`, destination port, capacity, and logical length when the graph exposes them | Buffer allocator, storage placement, and slot policy |
| `com.microsoft::GroupQueryAttention` | Component artifact/opset and graph ports; state groups still describe the graph-visible cache ABI | Which equivalent kernel implements the node |
| ONNX `Attention` | Standard opset and graph ports/state bindings | Flash, memory-efficient, or unfused kernel dispatch |
| Explicit paged attention | A versioned component contract is appropriate only when graph inputs expose block tables/slot mappings; the example binds both | Page allocator and physical page placement |
| Runtime-private paged substitution | No paging metadata: the graph remains ordinary Attention with its ordinary state ports | Runtime may substitute paged storage/kernels while preserving that ABI |

Operator spelling alone does not create allocator or storage policy. Conversely, a
graph-visible block table, slot mapping, write index, or logical length cannot be
hidden as a kernel choice because it is part of the component's typed ABI.

## Port and heterogeneous KV semantics

ONNX component artifacts are authoritative for port dtype, rank, shape, and
opset imports, so an ONNX-backed component may omit duplicated
`ports.inputs`/`ports.outputs` contracts. It must still declare semantic
`ports.roles` for values such as token ids and logits that ONNX cannot
identify. State ports are classified separately by each state group's aliases:
`input`, `output`, `role: key|value|combined`, and numeric `layer`.

`layer` orders and pairs buffers; it does not impose geometry. The Gemma 4
example deliberately uses independent `full_key_heads`, `full_value_heads`,
`sliding_key_heads`, and `sliding_value_heads` dimensions. A runtime reads each
actual graph port independently, so layers may have different KV head counts
and a layer may even expose different K and V head counts. Split groups only
when update discipline, layout, dtype, sequence axis, lifetime, or rollback
semantics differ—not merely because two aliases have different shapes.

## Gemma 4 E2B target and pruned shared-KV assistant

The Gemma 4 E2B pair (examples 23 and 24) exercises a hybrid-attention target and
its cacheless drafter with one generic vocabulary — no model name appears in the
schema. **Both examples are reduced illustrations**: the real target has 35
decoder layers with 15 physical KV owners (3 full-attention at layers 4/9/14,
head_dim 512; 12 sliding-attention, head_dim 256) and 20 shared layers that own
no cache, and the real drafter has 4 layers (3 sliding + 1 full). The YAML slices
below carry a reduced owner set (2 full + 1 sliding owner at illustrative
indices) so the catalogue stays readable; those owner counts and indices are
illustrative, not the model's real graph facts. The borrowed-KV and speculative
CONTRACT is shown exactly as the real graph exposes it.

The **target** (`google/gemma-4-E2B-it`, example 23) is a plain decoder whose
resolved decode ABI reports `kv_ownership: owned`. It declares:

- separate `full_attention` (global, `evictable_prefix: false`) and
  `sliding_attention` (local window 512, `evictable_prefix: true`) groups;
- heterogeneous global/local geometry: the real heterogeneity is head WIDTH — the
  global `full_head_dim` (512) is twice the local `sliding_head_dim` (256). It is
  grouped-query attention with one KV head (`num_key_value_heads: 1`), so key and
  value share one head-count symbol per group. (A model whose K and V head counts
  differ is equally expressible — see example 1 — this checkpoint's do not.)
- fewer physical KV owners than logical layers (`num_kv_shared_layers`): the real
  owners are the 3 full layers 4/9/14 and 12 sliding layers; `layer` orders and
  pairs the physical owners and does not enumerate every logical layer.

This E2B checkpoint is **dense** (`enable_moe_block: false` / `num_experts: null`),
so it declares no MoE metadata — none is invented. The sparse mixture-of-experts
variant is a **different model**, `google/gemma-4-26B-A4B-it` (example 25); MoE is
attributed there, never to E2B. `final_logit_softcapping` and
`tie_word_embeddings` are graph-internal to the E2B decoder artifact and are not
restated as metadata.

The **assistant** (`google/gemma-4-E2B-it-assistant`, example 24) shares one
workflow with the target and owns nothing. Its full/sliding aliases are
`access: read_only` and its carry is folded into the fused input, so its resolved
ABI is `kv_ownership: shared` with no KV transitions and no state pairs. The
speculative contract wires the rest generically:

- single merged borrow: the drafter takes one `shared_kv.full_attention.{key,
  value}` and one `shared_kv.sliding_attention.{key,value}` input — a merged view
  of each group that maps to no specific owner — so each read-only alias names one
  representative owner cell as its anchor and carries NO `layer`;
- `proposal_execution: {kind: chained, token_embedding_input, logits_output,
  folded_carry_output}` — the drafter emits `projected_state` as an output that
  re-enters as the trailing half of the fused `inputs_embeds =
  concat(target_input_embedding(token), carry)`; the first-step carry is
  `port_bindings.target_hidden_context`. The tied target embedding is
  graph-internal, so no external `shared_weights` file is referenced;
- `shared_state: [full_attention, sliding_attention]` names the frozen groups the
  drafter reads;
- the sparse, ordered-embedding LM head routes through centroids
  (`num_centroids`, `centroid_intermediate_top_k`) inside the graph, but the
  drafter still emits the full target vocabulary axis, so the relationship is
  `vocabulary: {kind: identical}`. (A drafter exposing a smaller pruned axis would
  use `subset`; one emitting centroid/cluster ids needing a translation table
  would use `mapped`.) With standard speculative rejection sampling the accepted
  output is the target's, so the drafter is `distribution_preserving: true` even
  with its lossy pruned head;
- `rollback_state` lists every rewound target KV cell; the folded carry has no
  state cell and is recomputed from committed tokens, so it is not rewound.

`crates/nxrt-metadata/tests/contracts/gemma4_e2b_workflow.rs` resolves both examples
and asserts this ownership, the read-only-versus-read-write split on the shared
groups, the layer-less merged borrow, the folded chained carry (and that it fails
closed and stays backward-compatible with the `recurrent` form), the identical
vocabulary, and the rollback coverage.

## Gemma 4 26B-A4B — the MoE variant (dense E2B is not)

`google/gemma-4-26B-A4B-it` (example 25) is the sparse mixture-of-experts model in
the Gemma 4 family; the E2B examples above are dense and must not be conflated
with it. Every fact below is verified from the pinned config (snapshot
`4d7ae498`) and `modeling_gemma4.py`, not extrapolated from E2B:

- **MoE FFN** — `enable_moe_block: true`, `num_experts: 128`, `top_k_experts: 8`,
  `moe_intermediate_size: 704`, plus an always-on dense **shared** expert
  (`intermediate_size: 2112`). The router scores with `softmax`, selects
  `top_k`, and normalizes the weights. Declared once under
  `model.mixture_of_experts` (128 routed + 1 shared, 8 per token) with legal
  expert-parallel facts under `model.sharding.expert_parallel`.
- **Hybrid attention** — 30 layers, 5:1 local:global (25 sliding + 5 full at
  layers 5/11/17/23/29), sliding window 1024.
- **Heterogeneous global/local geometry in both axes** — the global group has
  `num_global_key_value_heads: 2` at `global_head_dim: 512`; the local group has
  `num_key_value_heads: 8` at `head_dim: 256`. So the two groups differ in KV head
  COUNT and head WIDTH, expressed as independent symbolic axes. Grouped-query
  attention (16 query heads) with `attention_k_eq_v: true`.
- **No shared/pruned KV layers** — `num_kv_shared_layers: 0`, so every layer owns
  its KV. Cross-layer KV sharing is an E2B feature, absent here.

The catalogue slice is a reduced illustration (1 full + 1 sliding owner at real
indices); the real per-layer owner set is stated in the YAML comment.

## Existing evidence

The separate [Qwen Image Edit evidence record](../evidence/qwen-image-edit-2509/README.md)
and [`qwen_image_edit_workflow_e2e.rs`](../../../crates/nxrt-engine/tests/qwen_image_edit_workflow_e2e.rs)
are real repository evidence; they do not turn this illustrative catalogue YAML into
an artifact-backed package. ComfyUI import behavior is documented and tested through
[`COMFYUI_IMPORT.md`](../../../docs/genai/COMFYUI_IMPORT.md) and the
`nxrt-comfyui-config` crate. No outputs or metrics are claimed here.
