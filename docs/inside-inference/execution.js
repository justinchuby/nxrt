// Chapters 10–12 follow one authored workflow into a provider and back out
// through dispatch, reuse and retirement. Numeric costs are teaching inputs.
const docs = 'docs/architecture/'
const prep = docs + 'EP_GRAPH_PREPARATION.md'
const plans = docs + 'decisions/execution.md'
const fusion = docs + 'FUSION.md'
const backing = docs + 'TENSOR_BACKING_LIFETIME.md'

export const execution = [
  {
    chapter: 10,
    id: 'portable',
    title: 'What can move?',
    lead: 'In the guided SD15 example, two prompts produce two conditioning tensors. The loop reads both on every iteration. Which device should own each call?',
    why: 'Inference metadata already gives NXRT the dependency that matters for placement. Move a producer and its consumers may pay for a crossing. Move an entire loop together and its carried latent can stay local.',
    trace: [
      [
        'Resolve',
        'The workflow resolves text_encoder, denoiser and vae_decoder to component graphs. Schedule, guidance and solver calls also have their own graphs.',
      ],
      [
        'Count calls',
        'At four iterations, two prompt encodings feed eight denoiser calls. The VAE consumes the last latent once.',
      ],
      [
        'Find cuts',
        'The runtime can consider different placements for each component. Its session can also divide an individual graph into provider regions.',
      ],
    ],
    code: 'text_encoder: {graph: text_encoder/model.onnx.textproto}\ndenoiser: {graph: denoiser/model.onnx.textproto}\nvae_decoder: {graph: vae_decoder/model.onnx.textproto}',
    source: 'examples/inference_metadata/v3/28-sd15-guided.yaml',
    proof:
      'Run the loop for two iterations. The number of denoiser calls drops to four while the two prompt encodings and the final decode stay fixed.',
    status: 'V3 design',
  },
  {
    chapter: 10,
    id: 'capabilities',
    title: 'Can this provider take the call?',
    lead: 'Suppose a static accelerator can run the encoder but can handle only part of the denoiser. A single “device supported” flag would lose the most useful answer.',
    why: 'The session needs a claim for specific source work. An Execution Provider (EP) knows its operator versions, accepted shapes, layouts and numerical restrictions. Deployment supplies the available devices and permissions.',
    trace: [
      [
        'Inspect',
        'Check operator semantics, types, shapes, state effects and required outputs. A device that accepts a dtype can still decline the operation.',
      ],
      [
        'Specialize',
        'For a symbolic extent, the static EP may offer a guarded variant. It must prove that padding cannot affect the answer or advance state.',
      ],
      [
        'Admit',
        'A partial claim still needs legal neighbors, compatible boundaries and enough storage. Compare prices only after these checks.',
      ],
    ],
    code: 'Illustrative offers     CPU    GPU    ANE\ntext_encoder            yes    yes    yes\ndenoiser                yes    yes    part\nvae_decoder             yes    yes    yes',
    source: plans,
    proof:
      'Remove the only provider able to perform an uncovered operation. Refuse the incomplete plan and identify that operation. These offers describe a simulation, not measured Apple hardware support.',
    status: 'Simulation',
  },
  {
    chapter: 10,
    id: 'probe',
    title: 'Who gets to rewrite the graph?',
    lead: 'The first provider folds a constant, expands a node and then declines the region. The next provider still needs the authored operator it knows how to run.',
    why: 'NXRT isolates provider preparation. The session keeps a validated source after ingress. Each Rust EP can transform a private candidate through ExecutionProvider::optimize_graph. The default hook leaves it unchanged.',
    trace: [
      [
        'CPU',
        'Native CPU upgrades the standard domain to opset 29 privately and uses nxrt_ep_ops::optimize::standard for shared preparation.',
      ],
      [
        'CUDA',
        'Native CUDA can fold and fuse at authored versions. Its per-node route declines conversions that require extra operands or nodes.',
      ],
      [
        'ANE',
        'The ANE compiler can convert a private copy during claim and compilation. It maps a decomposition back to the original source operation.',
      ],
      [
        'Decline',
        'On a capability decline, the session can probe the next permitted provider from the preserved source. A device failure requires separate handling.',
      ],
    ],
    code: 'Preparation hooks\nExecutionProvider::optimize_graph\nnxrt_ep_ops::optimize::standard\nnxrt_ep_ops::optimize::current_opset',
    source: prep,
    proof:
      'Compare a second provider alone and after a failed first probe. Its input graph must preserve the same operator revisions, source identities and ordered boundary values.',
    status: 'Documented path',
  },
  {
    chapter: 10,
    id: 'placement',
    title: 'The faster encoder can lose',
    lead: 'Encoding both prompts takes three units on the GPU and one on the ANE in this example. The denoiser needs the results on the GPU. How much does that boundary cost?',
    why: 'The runtime compares complete legal choices. On this serial path, include transfer, layout changes, synchronization and queueing. Shared memory can remove a copy while leaving the other costs intact.',
    trace: [
      [
        'Stay local',
        'Both encodings cost 3 together. Eight denoiser calls cost 2 each. VAE costs 3. The GPU path totals 22. Other work is held equal.',
      ],
      [
        'Cross once',
        'The mixed path costs 20 before the combined handoff. A cost of 1 gives 21. A cost of 4 gives 24. The preferred plan changes at 2.',
      ],
      [
        'Change policy',
        'A strict memory ceiling can exclude the latency winner. For concurrent calls, examine overlap and the critical path before using these serial sums.',
      ],
    ],
    code: 'Teaching costs per turn\nGPU → GPU → GPU     3 + 8 × 2 + 3 = 22\nANE → GPU → GPU     1 + 8 × 2 + 3 + handoff\nBreak-even          handoff = 2',
    source: docs + 'decisions/placement.md',
    proof:
      'Raise the crossing cost from 1 to 4. Placement changes. The prompts, component graphs, solver schedule and requested output remain identical.',
    status: 'Simulation',
  },
  {
    chapter: 10,
    id: 'cover',
    title: 'Inside the denoiser',
    lead: 'Open the fixture’s denoiser graph. It reduces conditioning to a mean and adds it to a scaled sample and timestep. A provider could claim just the two additions.',
    why: 'A region is identified by source operations and observable boundaries. The session chooses a legal cover. Local graph IDs can change when the provider rewrites its copy.',
    trace: [
      [
        'Identify',
        'The two additions consume sample_term, cond_row and step_term. Only noise_pred leaves this region in the fixture.',
      ],
      [
        'Price',
        'If the three inputs live elsewhere, include transfers, conversions, waits and temporary peak storage. A two-operation claim can cost more than keeping both additions with their producers.',
      ],
      [
        'Revalidate',
        'Moving the additions to a new target changes bindings. Check the replacement against the original ordered ports and price it again if compilation changed the work.',
      ],
    ],
    code: 'Fixture graph, abbreviated\npartial    = Add(sample_term, cond_row)\nnoise_pred = Add(partial, step_term)',
    source: 'tests/fixtures/comfyui_workflows/txt2img_sd15/denoiser/model.onnx.textproto',
    proof:
      'Expose partial as a second graph output. A replacement offering only noise_pred now loses an observable result. Keep the intermediate or decline that replacement.',
    status: 'Simulation',
  },
  {
    chapter: 10,
    id: 'pressure',
    title: 'A caption request arrives',
    lead: 'The image is halfway through denoising when a second model needs low-latency audio processing. The text encoder has finished. Its outputs are still live.',
    why: 'The workflow knows which values the next iteration needs. The Resource Manager knows which allocations remain pinned. The scheduler chooses the next ready call within the grants available to both models.',
    trace: [
      [
        'Protect',
        'Keep both conditioning tensors and the current latent. An in-flight denoiser keeps its bindings until completion.',
      ],
      [
        'Reclaim',
        'If the text encoder has no outstanding users or capture pins, its idle pack may be evicted. Account for any shared backing still held by another session.',
      ],
      [
        'Reschedule',
        'At a safe boundary, admit captions and reconsider eligible plans for the next image step. Defer a call if its peak storage cannot be granted.',
      ],
    ],
    code: 'After solver step 2\nRetain    conditioning.conditional\n          conditioning.unconditional\n          latent.body\nReview    idle encoder pack',
    source: docs + 'RUNTIME_ARCHITECTURE.md',
    proof:
      'Hold an outstanding encoder lease during the interruption. The budget must still charge that backing even after the last encoder call has returned.',
    status: 'Design',
  },
  {
    chapter: 11,
    id: 'ep',
    title: 'Where optimization lives',
    lead: 'The session coordinates providers. Each provider decides which rewrites are legal and useful on its own target. They can share the mathematical proof.',
    why: 'A shared matcher can recognize a channel bias. Only the provider knows whether its kernel can consume the actual strides at the requested precision. Placing those decisions together keeps device policy out of the portable model.',
    trace: [
      [
        'Find',
        'nxrt-ir tracks typed values, uses and captures. nxrt-optimizer supplies reusable expression proofs and standard rewrites.',
      ],
      [
        'Choose',
        'An EP may compose shared preparation with nxrt-ep-ops. It controls pass order, conflicts, numerical permissions, layout and dispatch.',
      ],
      [
        'Return',
        'nxrt-session validates the offered source boundary and orchestrates placement. A plugin can use an independent compiler behind that boundary.',
      ],
    ],
    code: 'One example from the fusion catalog\nSigmoid(x) × x\nCPU / Drift    local Swish candidate\nCUDA           narrow kernel with two stores',
    source: fusion,
    proof:
      'Inspect the provider’s selected handler as well as the optimized graph. Two providers can recognize the same expression and dispatch different kernels.',
    status: 'Documented path',
  },
  {
    chapter: 11,
    id: 'fusion',
    title: 'Follow one MatMul',
    lead: 'Take a projection from a separate teaching graph. A bias and Gelu follow the matrix product. Can the provider avoid writing that product out to memory?',
    why: 'A match is only the beginning. Trace shapes, broadcasting, precision, captures and all readers. The provider may eliminate the intermediate only if every observation still agrees with the numerical contract.',
    trace: [
      [
        'Authored',
        'MatMul creates P. Add broadcasts the channel bias. Gelu produces Y. Assume only Y escapes.',
      ],
      [
        'Optimized',
        'An eligible bias can become part of Gemm. The provider may claim all three source nodes as one region if it preserves activation semantics and required rounding.',
      ],
      [
        'Prepared',
        'Bind the selected routine, packed weight identity, activation parameters, output slot and scratch requirements. Preserve the map back to the source nodes.',
      ],
      [
        'Physical',
        'A worker or command queue executes the bound work. Check actual stores and kernel launches to learn whether P was materialized.',
      ],
    ],
    code: 'Teaching graph\nP = MatMul(X, W)\nB = Add(P, bias)\nY = Gelu(B)',
    source: fusion,
    proof:
      'Add an observable reader of P. A single-output implementation that discards P must now decline. Repeat with a precision policy that requires an intermediate rounding step.',
    status: 'Simulation',
  },
  {
    chapter: 11,
    id: 'lower',
    title: 'How much compiler do we need?',
    lead: 'Suppose a tuned routine already implements the entire projection. NXRT can keep the original nodes and bind that routine directly to their region.',
    why: 'The common contract describes the inputs, results, effects and conditions for execution. A provider chooses how much internal representation it needs to meet that contract.',
    trace: [
      [
        'Standard dispatch',
        'Keep the operators and bind ordinary kernels. This is also a useful comparison path.',
      ],
      [
        'Direct region',
        'Bind a handwritten routine or short sequence to the covered nodes. Preserve their source provenance in the plan.',
      ],
      [
        'Private operator',
        'Rewrite the private graph when later passes benefit from a typed compound operation. Its kernel family can still vary by layout and shape.',
      ],
      [
        'Compiled partition',
        'A compiler-backed EP may emit a target program and guards for the same boundary. Only the selected implementation executes.',
      ],
    ],
    code: 'Common boundary for this example\nInputs     X, W, bias\nOutput     Y\nCoverage   MatMul, Add, Gelu',
    source: fusion,
    proof:
      'Swap a direct region binding for a compiled partition. Compare ordered outputs and effects on the same inputs. Check the new workspace peak before accepting the substitution.',
    status: 'Design',
  },
  {
    chapter: 11,
    id: 'kernel',
    title: 'One Gemm, different rows',
    lead: 'A single-token call may need one row of logits. Verification can need several. An identical projection can favor very different kernels.',
    why: 'The workflow or caller determines which outputs are required. The provider can gather rows before a row-independent projection and choose a compatible implementation. This keeps kernel variants out of the operator vocabulary.',
    trace: [
      [
        'Identify rows',
        'For ordinary prompt sampling select the last valid row. Preserve all requested positions in order when returning scores.',
      ],
      [
        'Dispatch',
        'For one row, consider a matrix-vector routine. For many rows, compare a packed matrix kernel. Include packing, alignment, scratch and reuse in that choice.',
      ],
      [
        'Validate',
        'An optimization can skip unobserved projection work only if it preserves all observable effects, including history updates.',
      ],
    ],
    code: 'Projection output at 128,000 FP32 logits per row\n8,192 rows     3.91 GiB\n    1 row       500 KiB',
    source: plans,
    proof:
      'Request scores for three nonadjacent positions. A last-row-only plan fails even when the same input length previously served a sampling request.',
    status: 'Design',
  },
  {
    chapter: 11,
    id: 'layout',
    title: 'Can the receiver borrow the bytes?',
    lead: 'A transposed tensor changes element order for its reader. NXRT can carry a view through dispatch if the consumer accepts the new strides and the backing remains valid.',
    why: 'Shape and strides tell a kernel how to address data. A retained backing keeps the allocation alive. The consumer still needs device access, a valid byte range and producer completion.',
    trace: [
      [
        'Describe',
        'For a 2 × 2 tensor, strides [2, 1] visit A B C D. Strides [1, 2] visit A C B D in the same storage.',
      ],
      [
        'Borrow',
        'For explicitly registered bindings, Rust dispatch can pass RetainedInputBacking through a genuine view. Validate the current device, offset and full strided extent.',
      ],
      [
        'Materialize',
        'A contiguous-only consumer needs a compatible copy or a different plan. The copy has its own lifetime and cannot inherit the original source capability.',
      ],
    ],
    code: 'Element offset = base + i × stride₀ + j × stride₁\nBacking         A B C D\nTranspose       A C B D',
    source: backing,
    proof:
      'Change the view offset so its last element exceeds the backing. Retaining the owner cannot make that out-of-bounds descriptor valid.',
    status: 'Documented path',
  },
  {
    chapter: 12,
    id: 'shapes',
    title: 'A guard is a promise about a call',
    lead: 'A one-token segment may be the tail of a long prompt. A plan prepared for an empty prefix cannot safely infer that precondition from width alone.',
    why: 'One symbolic decoder can support a dynamic path and several provider-owned specializations. The runtime checks what this call needs before selecting a prepared variant.',
    trace: [
      [
        'Describe the call',
        'Bind positions, valid lengths, input state version, requested output rows and the segment to execute.',
      ],
      [
        'Check the plan',
        'A static bucket can admit five positions into eight lanes only when padding is invisible to outputs and state. The provider owns that proof.',
      ],
      [
        'On a miss',
        'Before effects begin, choose another permitted plan, prepare a new variant or explain the unmet condition. Keep the original decoder portable.',
      ],
    ],
    code: 'Illustrative guard\nphysical lanes     8\nvalid positions    5\nhistory advance    5',
    source: plans,
    proof:
      'Compare the next decode step after a padded prompt against an unpadded run. Equal prompt logits alone can hide an incorrectly advanced cache.',
    status: 'Design',
  },
  {
    chapter: 12,
    id: 'replay',
    title: 'Reuse the work that stayed valid',
    lead: 'The denoiser is called twice per iteration with different conditioning. A prepared call can reuse dispatch decisions while each invocation supplies fresh values.',
    why: 'The workflow retains its loop predicate and solver order. Each EP may reuse a smaller stable region. CPU dispatch reuse and device command capture impose different requirements on the caller.',
    trace: [
      [
        'Prepare',
        'Record immutable packs, kernel bindings, ordered slots, required scratch and valid shapes. Keep request data outside the reusable plan.',
      ],
      [
        'Bind',
        'A CPU call can borrow new addresses. A capture may require fixed addresses, matching owner generations and compatible queue context.',
      ],
      [
        'Execute',
        'Replay only after the guards pass. Resolve completion, then return to the workflow for guidance, the solver and its next control-flow decision.',
      ],
    ],
    code: 'Same denoiser graph, different bindings\nCall 1    conditioning.unconditional\nCall 2    conditioning.conditional',
    source: plans,
    proof:
      'Rebind the second call to different storage and compare both predictions against independent runs. Measure warm dispatch separately from worker synchronization and first-call preparation.',
    status: 'Design',
  },
  {
    chapter: 12,
    id: 'lifetime',
    title: 'When can memory go back?',
    lead: 'The caller cancels an image request. An outstanding command may still read its latent. Returning the address immediately could corrupt the next request.',
    why: 'A cancelled request can lose permission to publish before its final device read completes. NXRT separates visibility, backing ownership and the evidence needed to recycle a resource.',
    trace: [
      [
        'Stop publication',
        'Abort the pending result and prevent new uses of a retiring plan. Previously submitted work keeps its required owners.',
      ],
      [
        'Drain',
        'Wait for actual completion and release dependent views and capture pins. Check validation registration retirement separately from transfer completion.',
      ],
      [
        'Reclaim',
        'Recycle proven-safe backing. If a buffer fence cannot be established, quarantine that backing and keep its charge. A separate failed slot retirement has its own scope.',
      ],
    ],
    code: 'Retirement checks\nNew submissions stopped\nLast device use complete\nLast dependent lease released',
    source: backing,
    proof:
      'Drop the original binding while a retained view remains. The allocation must survive. Release the view with a command still in flight and it must survive that interval too.',
    status: 'Documented path',
  },
]
