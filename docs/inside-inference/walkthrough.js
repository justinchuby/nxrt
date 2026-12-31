// A decision changes one assumption in a scene. The source is the owner of
// the rule, not a claim that this browser executes Rust.
const architecture = 'docs/architecture/'
const crate = (owner, file) => 'crates/nxrt-' + owner + '/src/' + file + '.rs'
export const walk = [
  {
    place: 'overview',
    title: 'Who owns the loop?',
    owner: 'Engine → workflow → session',
    text: 'Start with a session that can run a denoiser. Its graph returns noise_pred. Who calls it twice with different prompts, combines the estimates and knows when to decode an image?',
    test: 'Bypass the workflow',
    undo: 'Restore the package',
    results: [
      'The package supplies a program. The engine drives it and hands ready calls to graph sessions. Follow the return path up to the solver.',
      'The bare session still computes noise_pred. The caller now owns both invocations, the solver and termination. This is the same execution boundary a classifier can enter directly.',
    ],
    source: architecture + 'RUNTIME_ARCHITECTURE.md',
  },
  {
    place: 'package',
    title: 'Who validates the ports?',
    owner: 'nxrt-metadata → graph owner',
    text: 'display binds the visual interface to main. Parsing can check local names, but only the graph owner can confirm that denoiser supplies noise_pred. The resolver asks its environment for signatures. It opens no sessions itself. A graph owner can supply facts from an already prepared session.',
    test: 'Remove noise_pred',
    undo: 'Restore signature',
    results: [
      'A compatible signature lets the resolver lower the program into typed registers and calls. This says nothing about available GPU memory.',
      'The binding is invalid. Choosing a different GPU cannot repair a missing output. Distinguish this diagnostic from an unavailable capability so a host knows when another environment might help.',
    ],
    source: crate('metadata', 'program/resolve/mod'),
  },
  {
    place: 'workflow',
    title: 'Two calls, one graph',
    owner: 'nxrt-metadata · TypedPlan → Invoke',
    text: 'A typed Loop carries latent_state. Invoke names a component index and ordered registers. Both calls read the same model input and timestep. Switch calls and inspect which register changes. The graph has no reason to know about classifier-free guidance.',
    test: 'Bind positive prompt',
    undo: 'Bind negative prompt',
    results: [
      'The first noise estimate must stay live until guidance consumes both. A plan cache can reuse code here. A result cache keyed only by component would be wrong.',
      'The second call reuses the component identity. Its conditioning and result differ. Only after guidance_combine can solver_step produce latent.body for the next iteration.',
    ],
    source: crate('metadata', 'program/resolve/lower'),
  },
  {
    place: 'graph',
    title: 'Does a call imply a copy?',
    owner: 'nxrt-engine → nxrt-model-io → nxrt-session',
    text: 'The native workflow backend keeps an InferenceSession per component graph. Follow conditioning from text_encoder into denoiser. A Value carries a backing owner, so an interpreter can move a handle through the program without interpreting its bytes.',
    test: 'Require a host read',
    undo: 'Bind on device',
    results: [
      'On a compatible CUDA path, Value::from_external_memory_with_owner retains the output Tensor. DeviceIoBinding lends its buffer to the next session. Keep the owner alive through the last use.',
      'A host reader needs accessible bytes. Materialize at this boundary and account for the copy. Forcing every component through a host tensor would impose this cost even on a device-only loop.',
    ],
    source: crate('engine', 'pipeline/native_component'),
  },
  {
    place: 'session',
    title: 'Can these Adds disappear?',
    owner: 'nxrt-ir → nxrt-optimizer → EP',
    text: 'Follow partial between the final two Adds in the ONNX fixture. A shared matcher can find this expression. Only a provider can offer a cheaper implementation with the same rounding and observable ports.',
    test: 'Export partial',
    undo: 'Keep partial internal',
    results: [
      'A single-output region can keep partial private. The session checks the boundary while the EP can lower it to a kernel or a compiled partition.',
      'The extra wire crosses the region boundary. A noise_pred-only offer now loses an output. Return both values or keep separate bindings. No global fusion may erase this use.',
    ],
    source: architecture + 'EP_GRAPH_PREPARATION.md',
  },
  {
    place: 'provider',
    title: 'Who owns the rewrite?',
    owner: 'nxrt-session → nxrt-ep-api → EP',
    text: 'The session needs comparable offers against one source graph. Rewriting it in place for the first backend would force every other backend to understand that backend’s private vocabulary.',
    test: 'Inspect prepared call',
    undo: 'Inspect recognition',
    results: [
      'A provider borrows expression proofs from nxrt-optimizer. It decides whether the match pays for its own layouts, packing and available kernels.',
      'The accepted implementation may bind a direct callable or an entire executable. Keep the ordered ports and guards visible. A change of input address needs a valid binding even on replay.',
    ],
    source: crate('session', 'bound_program'),
  },
  {
    place: 'placement',
    title: 'A local win can lose',
    owner: 'EP offers → session cover → host policy',
    text: 'Eight denoiser calls share conditioning. Compare two plans for the turn. The encoder saves two units on ANE. The combined transfer is paid once if conditioning stays resident. An isolated encoder benchmark cannot price this edge.',
    test: 'Raise transfer cost',
    undo: 'Restore fast link',
    results: [
      'The mixed plan wins. A provider can price its own region. Comparing whole components also needs the program’s reuse counts and the cost of crossing providers.',
      'Only the chosen path changes. Keep the same authored components and eligible provider programs. Recheck the changed bindings before submitting work.',
    ],
    source: crate('session', 'placement'),
  },
  {
    place: 'services',
    title: 'Captions interrupt an image',
    owner: 'Model Host → scheduler → resource leases',
    text: 'The solver has finished a step. The latent must survive, but the next denoiser invocation has not started. A shared host can see a second model’s deadline. A captured kernel sequence cannot.',
    test: 'Admit captions',
    undo: 'Resume image',
    results: [
      'The program establishes readiness. Scheduling chooses among ready calls. A resource grant covers the invocation, including scratch space until completion.',
      'Defer the next step at this cut. Retain the latent. Retire completed scratch after its fence, then admit audio if it fits. Revalidate the denoiser grant on resume. This is a scheduling scenario, not live migration.',
    ],
    source: 'docs/whitepaper/08-scheduling.md',
  },
  {
    place: 'workflow',
    model: 'ace',
    title: 'What survives a new model?',
    owner: 'ACE Music · branch → nested loop',
    text: 'Replace the solver program with the music fixture. A token advances the outer loop. window_gate decides whether a nested diffusion loop runs. Baking “one token produces one output” into the engine would break this program.',
    test: 'Open the window',
    undo: 'Inspect waiting step',
    results: [
      'The branch skips synthesis. There is no audio to publish. The caller can continue driving the same program.',
      'The teaching trace takes the branch on window four. The inner loop runs dit_step before audio_decoder. A component executor still sees ordinary input and output bindings.',
    ],
    source: 'examples/inference_metadata/v3/30-ace-music-streaming.yaml',
  },
  {
    place: 'workflow',
    model: 'code',
    title: 'What crosses a turn?',
    owner: 'generate → decoder.history → past / present',
    text: 'The function binds a logical cache slot to the decoder. A caller can fork the conversation group. The graph names past and present, leaving page size and allocation outside the package.',
    test: 'Advance the candidate',
    undo: 'Inspect first successor',
    results: [
      'One decoder invocation produces a successor. A known-function fast path must agree with the explicit body on the stream and state effects.',
      'A later candidate can depend on earlier private successors. Verification policy chooses acceptance. The state implementation must be able to represent the accepted cut before publication.',
    ],
    source: 'specs/inference/examples/generate.yaml',
  },
  {
    place: 'memory',
    model: 'code',
    title: 'Who owns page three?',
    owner: 'Logical version → store → kernel view',
    text: 'Select a logical block. The page table maps it to storage. A paged attention kernel can consume that mapping directly. A dense fallback may need a gather whose cost belongs in the plan.',
    test: 'Repack contiguous',
    undo: 'Restore page table',
    results: [
      'Forks may share a sealed prefix. On append, isolate a shared writable tail. An old reader must still observe the original bytes.',
      'Changing representation leaves past and present untouched. Copy or retain old pages until their readers finish. Aborting the candidate must leave the original version readable.',
    ],
    source: architecture + 'STATE_OPERATORS.md',
  },
  {
    place: 'search',
    title: 'What may an agent optimize?',
    owner: 'White paper · the two search loops',
    text: 'The same distinction applies to development. An agent may change a page allocator or a fusion inside the contract. A faster patch that leaks a rejected token is outside the feasible set at any speed.',
    test: 'Evaluate held-out work',
    undo: 'Show training workload',
    results: [
      'The surface illustrates valid implementations scored on one workload. A narrow specialization wins. Compare its cost on short requests, forks and concurrent readers.',
      'The winner moves. Keep the implementation search inside the contracts. Revisit a contract in the outer loop only when evidence shows it excludes useful legal designs.',
    ],
    source: 'docs/whitepaper/04-evolution.md',
  },
]
export function pricePlan(steps, slow) {
  const common = steps * 2 * 2 + 3
  const transfer = slow ? 4 : 1
  const local = common + 3,
    mixed = common + 1 + transfer
  return { local, mixed, transfer, encoder: mixed < local ? 2 : 1 }
}
