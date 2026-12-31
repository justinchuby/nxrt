// Part II follows a public name down to a graph port, then back out to a result.
const architecture = 'docs/architecture/'
const authoring = architecture + 'decisions/authoring.md'
const examples = 'examples/inference_metadata/v3/'
const generate = 'specs/inference/examples/generate.yaml'
const guided = examples + '28-sd15-guided.yaml'

export const model = [
  {
    chapter: 4,
    id: 'primitives',
    title: 'Start with one call',
    lead: 'What can a caller learn from a classifier it has never seen? Follow the name sample all the way to the graph input x.',
    why: 'NXRT separates the names an application uses from those an exporter chose. For this classifier, the entire workflow fits in two instructions.',
    code: `- invoke:
    component: score
    inputs: {x: features}
    outputs: {y: predictions}
- emit: {value: predictions, output: scores}`,
    trace: [
      [
        'Interface',
        'classify maps sample to the predict program’s features input. The value must be float32 with shape [1, 16].',
      ],
      [
        'Component',
        'score resolves to graphs/classifier.onnx. The invocation feeds features to x and names graph output y locally as predictions.',
      ],
      [
        'Result',
        'emit makes predictions the program result scores. The interface exposes scores as confidence. No state, loop or task driver is required.',
      ],
    ],
    proof:
      'Rename confidence to raw_scores. The four output values stay identical. Only a computation in the graph or program could normalize them.',
    source: 'specs/inference/examples/classify.yaml',
    status: 'V3 design',
  },
  {
    chapter: 4,
    id: 'vision',
    title: 'From pixels to ten scores',
    lead: 'A handwritten digit arrives as an image. The trained graph still calls its input Input3. Who should know that name?',
    why: 'The mobile MNIST package binds the exporter’s names once. A low-level client can read scores directly while an application driver can interpret them as classification logits.',
    code: `- invoke:
    component: mnist
    inputs: {Input3: image}
    outputs: {Plus214_Output_0: r.scores}
- {emit: {output: scores, value: r.scores}}`,
    trace: [
      [
        'Input',
        'The caller supplies image as float32 [1, 1, 28, 28]. The input contract gives a camera application a concrete preprocessing target.',
      ],
      [
        'Graph',
        'main invokes model.onnx once. Its ten scores cross the component boundary through Plus214_Output_0.',
      ],
      [
        'Two callers',
        'scores is a direct projection. classification declares pkg.nxrt.classification@1 and identifies image and logits for a compatible driver.',
      ],
    ],
    proof:
      'A raw RGB camera frame does not fit the declared port. The host needs an explicit conversion before invocation.',
    source: examples + 'mobile/mnist.yaml',
    status: 'V3 design',
  },
  {
    chapter: 4,
    id: 'music',
    title: 'A token can produce no audio',
    lead: 'ACE Music has two clocks. The language model advances a token at a time. Audio synthesis starts only when a window is ready.',
    why: 'The package expresses the relationship with a branch and a nested loop. The same interpreter that runs a single classifier call can follow both clocks.',
    code: `- branch:
    when: step.window_ready
    then:
    - loop:
        limit: package.dit_steps
        while: package.dit_continue
        index: dit.step_idx`,
    trace: [
      [
        'Advance',
        'The language components bind opaque KV, recurrent and convolution histories. token_policy selects a token. window_gate updates the buffer and cursor.',
      ],
      [
        'Branch',
        'A false step.window_ready skips synthesis. A true value starts a bounded diffusion loop conditioned on the buffered tokens and song text.',
      ],
      [
        'Publish',
        'audio_decoder produces PCM. The program appends on axis 2 and later finalizes the audio stream. The listen_main interface supplies the audio encoding.',
      ],
    ],
    proof:
      'Trace a window that is one token short. No PCM chunk should appear. Even finalization cannot authorize irreversible playback before commit.',
    source: examples + '30-ace-music-streaming.yaml',
    status: 'V3 design',
  },
  {
    chapter: 5,
    id: 'importers',
    title: 'Where does topology come from?',
    lead: 'A GGUF checkpoint gives us parameters and conventions. A Torch exported program already gives us a graph. They can meet at the same dense projection.',
    why: 'An importer should resolve the facts specific to its source. Mobius exposes several points of entry so frontends can share exactly the work they have in common.',
    code: `Source walkthrough

GGUF     → parameter roles → module
Torch    → existing graph values

Both     → shared operation → ONNX`,
    trace: [
      [
        'Checkpoint',
        'Resolve configuration, topology and parameter roles. Build a known component when the source supplies enough evidence.',
      ],
      [
        'Exported graph',
        'Traverse existing operations. Pass resolved operands to a functional builder instead of reconstructing the original model class.',
      ],
      [
        'Convergence',
        'The shared operation checks operand geometry. Assembly receives graph outputs, parameter references and a local port contract.',
      ],
    ],
    proof:
      'If two weights have identical shapes, shape alone cannot decide which is the gate. Reject an ambiguous source binding before building the graph.',
    source: authoring,
    status: 'Design',
  },
  {
    chapter: 5,
    id: 'author',
    title: 'One projection, many frontends',
    lead: 'A gated block uses three Linear modules. Each binds its own parameters. All three can reuse the same lowering rule.',
    why: 'Mobius separates graph-independent Parameter descriptors from graph-owned Value handles. A module can be reused across graphs while each invocation builds fresh graph edges.',
    code: `let gate = self.gate.forward(op, x.clone())?;
let gate = Activation::Silu.forward(op, gate)?;
let up = self.up.forward(op, x)?;
let mixed = op.mul(&gate, &up)?;
self.down.forward(op, mixed)`,
    trace: [
      [
        'Bind',
        'nn::Linear resolves parameters. A frontend with already-bound operands can call functional::linear directly.',
      ],
      [
        'Emit',
        'For a compatible matrix and dense weight stored as [out, in], Gemm with transB can consume the original rows. The graph records the transpose.',
      ],
      [
        'Prepare',
        'A provider can pack those rows for a specific kernel later. The model author leaves tile sizes and device formats open.',
      ],
    ],
    proof:
      'A batched weight or different quantized arithmetic can invalidate this Gemm lowering. A shared builder must check the preconditions before choosing it.',
    source: architecture + 'MOBIUS_MODELING.md',
    status: 'Documented path',
  },
  {
    chapter: 5,
    id: 'weights',
    title: 'Follow one weight range',
    lead: 'Two components reference the same matrix. They can share its portable bytes even if their providers need different packed copies.',
    why: 'Model assembly records which immutable owner supplies a range. Deployment can then decide how many physical representations are worth keeping.',
    code: `Stored ZIP member · address calculation

range start = payload start + tensor offset
range end   = range start + tensor length`,
    trace: [
      [
        'Assemble',
        'Resolve weight keys against the final graphs after pruning and renaming. Preserve the admitted owner and original dtype.',
      ],
      [
        'Load',
        'For an uncompressed member, check both additions for overflow and check the complete range against the member bounds.',
      ],
      [
        'Specialize',
        'Warmup can populate a local cache. Repacking the distribution with compatible artifacts requires an explicit export.',
      ],
    ],
    proof:
      'Try the same address calculation on a compressed member. Its archive offsets locate compressed bytes. The loader needs a different access path.',
    source: authoring,
    status: 'Design',
  },
  {
    chapter: 6,
    id: 'package',
    title: 'What travels with a model?',
    lead: 'A graph exposes ports. A downloadable generator also needs to tell the host how to keep history, choose the next token and stop.',
    why: 'An application can supply these decisions in code. A self-contained package carries them as checked declarations, executable bodies and referenced assets.',
    code: `schema_version: v3
default: generate
state:
  history: {type: pkg.nxrt.state.KVCache, initial: empty}
groups:
  conversation: {members: [history], fork: true}`,
    trace: [
      [
        'Open',
        'Read the schema revision and select generate. The declaration identifies a logical history slot, an empty initial value and a group that permits a fork.',
      ],
      [
        'Resolve',
        'Locate the decoder and greedy graphs, the local generation function and assets needed by the chosen interface. Check that a compatible constructor can create the history.',
      ],
      [
        'Instantiate',
        'Allocate live state within the execution environment. Two fresh conversations can use the same package without sharing mutable history.',
      ],
    ],
    proof:
      'The linked YAML is a V3 metadata fixture. A host still needs its referenced graphs. A V2-only reader must reject the revision.',
    source: generate,
    status: 'V3 design',
  },
  {
    chapter: 6,
    id: 'bindings',
    title: 'Trace one binding',
    lead: 'The function asks for cache. The package calls it history. The decoder sees past and returns present. Each name belongs to a different scope.',
    why: 'The function can be reused because the caller supplies its component and slot bindings. The decoder can change its storage layout without changing this mapping.',
    code: `components:
  decoder:
    graph: graphs/decoder.onnx
    slots:
      history: {input: past, successor: present}`,
    trace: [
      [
        'Function',
        'The formal step component requires a cache slot of type pkg.nxrt.state.KVCache and promises a successor.',
      ],
      [
        'Call site',
        'generate binds step to decoder and cache to history. The component declaration connects history to the graph ports shown here.',
      ],
      [
        'Invocation',
        'past receives the current version. A successful present becomes a candidate for later steps. The enclosing turn controls publication.',
      ],
    ],
    proof:
      'A graph with a tensor named past cannot satisfy an opaque KV port merely by matching its spelling. In the state chapter, follow this exact binding into a paged store.',
    source: generate,
    status: 'V3 design',
  },
  {
    chapter: 6,
    id: 'interfaces',
    title: 'Text or token IDs?',
    lead: 'Two applications want the same generator. One already has token IDs. The other supplies text. How much of the package can each host use?',
    why: 'An application interface adds a public way to use a program. It preserves the program’s control flow, state ownership and publication rules.',
    code: `interfaces:
  generate_ids:
    program: generate
  complete:
    program: generate
    contract: org.example.completion@1
    requirement: optional
    parameters: {tokenizer: assets/tokenizer.json}`,
    trace: [
      [
        'Direct',
        'Call generate with typed start and limit values. The caller consumes token events.',
      ],
      [
        'Projection',
        'generate_ids exposes the same ports through an identity mapping. The core can resolve it without a task driver.',
      ],
      [
        'Driver',
        'complete needs a trusted implementation of the exact versioned contract and its tokenizer. The implementation handles the text boundary.',
      ],
    ],
    proof:
      'Remove the completion driver. generate_ids remains usable. Change the declaration to required and the same missing driver blocks package admission.',
    source: generate,
    status: 'V3 design',
  },
  {
    chapter: 6,
    id: 'resolution',
    title: 'Supported where?',
    lead: 'A host already tokenizes text in its application driver. Can a workflow invoke that tokenizer as a component? Only if the host admits it at that boundary.',
    why: 'NXRT resolves a requirement against a particular environment. An application driver coordinates a task, a component provider serves one step, and a graph EP implements a graph or region.',
    code: `Resolution walkthrough

Driver      tokenizer available
Step        no admitted provider
Graph EP    classifier available`,
    trace: [
      [
        'Validate',
        'Check structure and references offline. A valid declaration alone cannot guarantee local execution.',
      ],
      [
        'Resolve',
        'Inspect both arms of reachable branches against allowed registrations. Identify the failing field, version and boundary for an unavailable step.',
      ],
      [
        'Admit',
        'Prepare an eligible entry under current limits. A resource denial can be temporary. Revoking a provider permission invalidates its binding.',
      ],
    ],
    proof:
      'A tokenizer registered only for a driver cannot satisfy the step. An unrelated graph-only classifier can still run if no package-wide requirement fails.',
    source: architecture + 'COMPONENT_RESOLUTION.md',
    status: 'V3 design',
  },
  {
    chapter: 7,
    id: 'functions',
    title: 'A fast path with a definition',
    lead: 'A runtime recognizes a generation loop and can prepare it as a unit. What should a host do when it has never heard of that loop?',
    why: 'The package supplies a local Workflow Function with a typed signature and an executable body. Every compatible host has a reference for the behavior it must preserve.',
    code: `- call:
    function: org.example.generate@1
    components:
      step: {component: decoder, slots: {cache: history}}
      select: greedy
    inputs: {seed: start, bound: limit}
    outputs: {stream: tokens}`,
    trace: [
      [
        'Bind',
        'Resolve the exact local identity. Check component signatures, slot types, inputs and output families at the call site.',
      ],
      [
        'Expand',
        'The body invokes step and select inside a bounded loop. A host can execute those primitives without a dedicated generation implementation.',
      ],
      [
        'Substitute',
        'An optimized region may implement the whole call if it preserves observable behavior, including effects, termination, ordering and recovery.',
      ],
    ],
    proof:
      'A fast path that returns the same final token but drops earlier stream events fails this contract. Fall back to the body when available.',
    source: generate,
    status: 'V3 design',
  },
  {
    chapter: 7,
    id: 'generate',
    title: 'Which value crosses the loop?',
    lead: 'After the first decoder call, two things change. The program carries a token. The decoder’s history slot also has a successor.',
    why: 'Explicit loop values express ordinary dataflow. State bindings handle opaque histories whose physical representation can vary by provider.',
    code: `- loop:
    limit: bound
    while: active
    carry:
      current: {initial: seed, next: chosen}
      active: {initial: true, next: running}`,
    trace: [
      [
        'Enter',
        'The caller supplies start as seed and limit as bound. The first step reads current and the slot’s initial history.',
      ],
      [
        'Choose',
        'step produces scores. select consumes scores and returns chosen plus running. The body emits chosen as an event.',
      ],
      [
        'Repeat',
        'If running is true and the bound permits, chosen becomes current. The next decoder invocation sees the candidate history.',
      ],
    ],
    proof:
      'With a bound of one, a true running flag cannot trigger a second invocation. A nested function call introduces no independent commit.',
    source: generate,
    status: 'V3 design',
  },
  {
    chapter: 7,
    id: 'diffusion',
    title: 'Follow a latent',
    lead: 'Now replace the token with a four-channel latent. The same loop machinery drives guided Stable Diffusion. The package chooses which computations repeat.',
    why: 'The SD 1.5 example keeps prompt conditioning outside the loop and carries the updated latent as an ordinary tensor. Its small numerical fixture makes each solver step inspectable.',
    code: `limit: request.max_iterations
while: loop_0_active
index: loop.iteration
carry:
  latent_state: {initial: diffusion.noise, next: latent.body}
  loop_0_active: {initial: package.loop_0_active, next: loop.continue}`,
    trace: [
      [
        'Setup',
        'Create the schedule and seeded noise. Invoke text_encoder once for each prompt. Both conditioning tensors remain live across iterations.',
      ],
      [
        'Predict',
        'Look up the timestep and scale the sample. Invoke the same denoiser twice with different conditioning. Keep the predictions distinct.',
      ],
      [
        'Advance',
        'guidance_combine produces one estimate. solver_step updates the latent. Its output latent.body becomes the next latent_state.',
      ],
      [
        'Decode',
        'After the loop, vae_decoder consumes the final latent once. main emits image and latent. The display interface identifies the image range.',
      ],
    ],
    proof:
      'At the default four iterations, count two text encoder calls, eight denoiser calls and one VAE call. Increasing the limit alone cannot extend the fixture’s finite schedule.',
    source: guided,
    status: 'V3 design',
  },
  {
    chapter: 7,
    id: 'policy',
    title: 'Who owns the next step?',
    lead: 'The solver consumes a prediction and the current sample. A graph defines its arithmetic. The workflow orders the calls. The provider can optimize the arithmetic.',
    why: 'The application can replace a solver through the package when its signatures, schedule and assumptions agree. The runtime needs no family-specific sampler branch.',
    code: `- invoke:
    component: solver_step
    inputs:
      sample: latent_state
      estimate: denoiser.estimate
      step: loop.iteration
      schedule: diffusion.schedule
    outputs: {next_state: latent.body}`,
    trace: [
      [
        'Arithmetic',
        'The fixture gathers adjacent schedule entries. It multiplies the estimate by their difference and adds the result to the current sample.',
      ],
      [
        'Dependency',
        'A consumer of latent.body must wait for the solver. Both guidance predictions must be available before the estimate can be formed.',
      ],
      [
        'Placement',
        'Putting the solver on another device can require a transfer every iteration. The earlier text encoder runs only during setup. Price each boundary at its actual frequency.',
      ],
    ],
    proof:
      'Move the solver while keeping the same graph contract. Compare the final latent and image against the fixture, then count the extra crossings. This is the placement problem in Part III.',
    source: guided,
    status: 'V3 design',
  },
]
