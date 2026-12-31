// Part IV follows the same observable contracts across different resource scopes.
export const deployment = [
  {
    chapter: 14,
    id: 'deploy',
    title: 'What can disappear at build time?',
    lead: 'Give a phone and a fixed appliance the same handwritten digit. Both owe the caller ten scores. How much runtime must each ship?',
    why: 'The mobile MNIST example gives us a fixed input and one component. That makes it possible to ask which decisions still depend on the machine at the moment of use.',
    trace: [
      [
        'Bind the package',
        'The V3 classification interface names image and scores. Program main maps image to graph input Input3 and publishes Plus214_Output_0 through r.scores. The app never needs those graph names.',
      ],
      [
        'Fix a target',
        'For a microcontroller with known memory and kernels, the build could resolve the one invoke, assign static buffers and emit a direct call. The caller still owes a float32 image of shape [1, 1, 28, 28].',
      ],
      [
        'Keep a choice live',
        'On a phone, a prepared accelerator plan may become unavailable. Check the target and its guards, then use a compatible CPU path if allowed. The same classification contract survives both choices.',
      ],
    ],
    code: `classification:
  program: main
  contract: pkg.nxrt.classification@1
  parameters: {input: image, logits: scores}`,
    source: 'examples/inference_metadata/v3/mobile/mnist.yaml',
    proof:
      'Compare all ten scores against the graph under the agreed tolerance. A matching top label can hide nine wrong values. The appliance is a deployment design exercise.',
    status: 'Design',
  },
  {
    chapter: 14,
    id: 'broker',
    title: 'Two tabs, one memory budget',
    lead: 'A tab is halfway through diffusion when a foreground tab starts live captions. Who can give the recognizer enough space?',
    why: 'The browser knows which tab matters now. The runtime knows which model data remains live. A deadline alone cannot establish that reclaiming a buffer is safe.',
    trace: [
      [
        'Delegate authority',
        'Bind a common ResourceManager before either engine loads weights. Cloned handles share allocation records and compatible memory authorities. An SDK concurrency limit alone cannot account for both models.',
      ],
      [
        'Find the safe cut',
        'In the guided SD example, text_encoder has produced both conditioning tensors. An idle encoder pack may be releasable after its final read. The denoiser still needs conditioning and the current latent.',
      ],
      [
        'Admit the next step',
        'The scheduler considers the ready speech call at a safe boundary. Include workspace and transfers in its incremental peak. If it cannot fit, defer it or choose another eligible plan. Keep each tab’s state private.',
      ],
    ],
    code: `Budget exercise · illustrative units
Parent capacity             10
Image work held              8
Caption workspace           +4
Retire idle pack            −2
Peak after retirement       10`,
    source: 'docs/architecture/decisions/host.md',
    proof:
      'Delay the encoder completion fence. The two units still count and admission must wait. The browser broker is a proposed integration around existing engine resource handles.',
    status: 'Simulation',
  },
  {
    chapter: 14,
    id: 'server',
    title: 'Who owns the video job?',
    lead: 'A client asks for a video, disconnects, then polls for the result. Which parts of NXRT should know about the job ID?',
    why: 'A model can be useful to several protocols. Keeping the job lifecycle in the adapter lets the same package run through an embedded application without an HTTP service.',
    trace: [
      [
        'Decode the request',
        'nxrt-server adapts a NIM-style POST /v1/infer or a video-specific request. The route owns wire options, job handles and what disconnection means for that endpoint.',
      ],
      [
        'Check the capability',
        'nxrt-serving resolves the requested task against the loaded package. For example, the V3 Cosmos rollout emits predicted_observation, latent and next_world_state. Those outputs alone do not promise encoded video.',
      ],
      [
        'Execute and deliver',
        'For an eligible package, the video paths share preparation and execution. A synchronous client receives the result directly. An asynchronous client gets a job ID and retrieves retained content later.',
      ],
    ],
    code: `Route walkthrough
POST /v1/infer
POST /v1/videos/sync
Create job → poll → retrieve
          ↓
Shared video execution`,
    source: 'docs/architecture/decisions/usage.md',
    proof:
      'Try a task the package lacks and an unknown job ID. The first tests capability resolution. The second tests the adapter. The in-process route fixture covers both boundaries.',
    status: 'Implemented',
  },
  {
    chapter: 15,
    id: 'ranks',
    title: 'Who must say yes before launch?',
    lead: 'One GPU cannot hold the model. Split the layers across four Macs and every token now depends on three network crossings.',
    why: 'An ONNX device assignment can suggest a split. It cannot establish which endpoints are reachable today, whether every rank has space or when the next collective may begin.',
    trace: [
      [
        'Choose the cut',
        'Start with contiguous stages and load weights locally. For a two-GPU workstation also price tensor shards. Account for startup, staging and the actual direction of each transfer.',
      ],
      [
        'Reserve together',
        'The coordinator proposes a plan epoch, step and communication order. Each required rank checks local kernels and reserves its state, workspace and receive buffers. One refusal releases provisional grants before launch.',
      ],
      [
        'Resolve the step',
        'Local EPs execute their regions. Transport reports completion. A lost participant leaves the step unresolved, so withhold publication and recover only from a valid common cut.',
      ],
    ],
    code: `One token · FP16 · width 8,192
8,192 × 2 bytes = 16 KiB
4 stages → 3 crossings
3 × 16 KiB = 48 KiB minimum`,
    source: 'docs/architecture/decisions/placement.md',
    proof:
      'Refuse rank 2 before dispatch. No rank may enter the collective. nxrt-comm supplies an in-process reference backend. The multi-host coordinator remains a design target.',
    status: 'Design',
  },
  {
    chapter: 15,
    id: 'parallel',
    title: 'Two copies, one contribution',
    lead: 'The router selects experts 2 and 7 for one token. Two GPUs each have a copy of expert 7. How many times should its result count?',
    why: 'The Gemma MoE V3 example invokes one decoder component. The router inside the graph determines the contributors. The deployment may choose where to execute each one without adding a replica list to the program.',
    trace: [
      [
        'Preserve identity',
        'Carry the original token index, top-k slot and coefficient with each routed row. Bind each contribution to one eligible copy under a single placement epoch.',
      ],
      [
        'Exchange rows',
        'Group by destination and retain the inverse mapping. Agree on counts and reserve receive space before dispatch. Even a rank with zero rows must follow the collective protocol.',
      ],
      [
        'Restore order',
        'The local EP evaluates grouped expert bodies. Return outputs, undo the permutation and apply the graph’s coefficients in the required reduction order. Include any shared path separately.',
      ],
    ],
    code: `Routing example · one token x
Rank 0 holds E2, E7
Rank 1 holds E7
y = 0.3 E2(x) + 0.7 E7(x)`,
    source: 'docs/architecture/decisions/moe.md',
    proof:
      'Force both copies of E7 to finish and reverse arrival order. Counting both adds a spurious 0.7 E7(x). Compare contributions with the unpartitioned decoder before comparing latency.',
    status: 'Design',
  },
  {
    chapter: 15,
    id: 'offload',
    title: 'Move the weights or move the row?',
    lead: 'Keep the same route. Now expert 7 is cold on the GPU and packed in host memory. A single decode row and a long prefill can favor different placements.',
    why: 'The V3 decoder invocation stays fixed. Below it, NXRT can price an eligible routed group with caller-supplied costs. The cost estimate grants no memory and initiates no transfer.',
    trace: [
      [
        'Describe the bank',
        'The provider identifies supported expert bodies and their weight ranges. Check representation, adapter and compatible pack before treating a resident copy as usable.',
      ],
      [
        'Price complete groups',
        'ExpertCostEstimate separates fixed fragment overhead from per-row cost. Include gathering, binding, copies and the return path. A CPU group may avoid a weight fill. More rows may amortize that fill.',
      ],
      [
        'Bind the winner',
        'Reserve the required storage and choose a compatible execution path. A host miss path returns the selected contribution. A GPU fill must complete before the kernel reads it. Both preserve the graph’s coefficient.',
      ],
    ],
    code: `Illustrative cost · one fragment
CPU    2 + 5 × rows
GPU   20 + 1 × rows
 1 row     7 vs 21
16 rows   82 vs 36`,
    source: 'crates/nxrt-ep-api/src/expert_placement.rs',
    proof:
      'Hold the route fixed while changing only the row count. The modeled winner switches. These are invented units. Actual placement needs estimates for the specific backend and residency regime.',
    status: 'Simulation',
  },
  {
    chapter: 15,
    id: 'prefetch',
    title: 'A prediction can be wrong',
    lead: 'Suppose we start loading expert 7 during the preceding layer. The real router selects expert 3. What must survive the mistake?',
    why: 'CUDA route observations and weight prefetch are separate mechanisms in NXRT. Learning which expert comes next is a research proposal. Its mistakes must cost bounded work without changing the model’s answer.',
    trace: [
      [
        'Observe',
        'A completed route window describes previous demand. A predictor could use it to request a revocable fill. Keep mandatory progress funded and charge the predictor’s own work.',
      ],
      [
        'Check the actual route',
        'A hit needs a completed binding for the exact model revision, layer, expert, encoding, adapter and target layout. On this miss, serve expert 3 through the required path.',
      ],
      [
        'Retire unused work',
        'Cancel unused fills where possible. Keep submitted DMA buffers and charges until completion. Count wasted bytes and any delay to foreground work, even if a later prediction hits.',
      ],
    ],
    code: `Miss walkthrough
Layer n       predict 7 → stage W7
Layer n + 1   router selects 3
Required      execute E3
Unused W7     retire after fence`,
    source: 'docs/architecture/decisions/moe.md',
    proof:
      'Force wrong predictions under a fixed memory ceiling. Compare outputs, exposed stalls, p99 token latency and transfer bytes with prediction disabled. A higher hit rate alone cannot justify a default.',
    status: 'Research',
  },
  {
    chapter: 16,
    id: 'agent',
    title: 'The agent is waiting on a tool',
    lead: 'A coding agent reaches a tool call. Another agent wants the device. Which parts of the first request can NXRT safely lend out?',
    why: 'In the V3 generation example, a function’s cache maps to history. Its conversation group permits a fork. Neither the logical slot nor the permission says how much device memory a paused branch can release.',
    trace: [
      [
        'Finish the turn',
        'Resolve the generation turn before acting on a committed tool request. The application owns the external action. A runtime rollback cannot undo a file edit.',
      ],
      [
        'Yield capacity',
        'Retire scratch after the last dependent operation. Keep retained history charged. A fork checks every group in the recovery closure and isolates later writes. Immutable weights can be shared independently.',
      ],
      [
        'Resume deliberately',
        'The application supplies the new tool result. Reuse a compatible prefix or recompute from the first changed input after compaction. Context selection belongs to the agent application.',
      ],
    ],
    code: `state:
  history: {type: pkg.nxrt.state.KVCache, initial: empty}
groups:
  conversation: {members: [history], fork: true}`,
    source: 'specs/inference/examples/generate.yaml',
    proof:
      'Fork two branches, change one tool response and resume in reverse order. Each result should agree with its own independent run. Measure time to resume with a competing agent present.',
    status: 'V3 design',
  },
  {
    chapter: 16,
    id: 'assistant',
    title: 'Interrupt the speaker',
    lead: 'The assistant starts speaking. You interrupt. The moment that matters is whether the old turn committed before the cancellation arrived.',
    why: 'The nxrt-serving assistant fixture runs recognition, language and synthesis workers under one Model Host. A separate publication workflow lets the test control the commit boundary without a microphone or server.',
    trace: [
      [
        'Start a turn',
        'The host starts a language run from the recognized transcript. Independent workers share the resource scope. A bounded sink holds the output packet while the test controls delivery.',
      ],
      [
        'Cancel before commit',
        'Cancel provisional work and discard the preview. Preserve the previous committed history. Release outstanding payload leases before counting the stream’s capacity as free.',
      ],
      [
        'Cancel after commit',
        'Stop subsequent delivery. Already played audio is irreversible and a committed turn remains committed. The next request must observe the correct baseline.',
      ],
    ],
    code: `Fixture excerpts · separate operations
sink.control.cancel();
run.control.cancel();
drop(first);
drop(staged);`,
    source: 'crates/nxrt-serving/tests/support/assistant.rs',
    proof:
      'Exercise both cancellation timings and compare a fresh completion with the direct runner. This deterministic fixture uses V2 publication metadata. It establishes coordination behavior. Measuring acoustic quality requires real audio.',
    status: 'Implemented',
  },
  {
    chapter: 16,
    id: 'evidence',
    title: 'Can a real caller tell?',
    lead: 'Return to the decision that opened this story. A faster implementation wins only if the people using the system still get what the contract promises.',
    why: 'A kernel test can pass while a server loses a cancellation, an SDK exposes a provisional token or a resumed agent reads the wrong prefix. Each failure belongs to a different boundary.',
    trace: [
      [
        'Hold the request fixed',
        'Start with the same verified package, seed and logical inputs. Compare a direct public API call with the SDK or Playground path. Inspect committed outputs and state before timing.',
      ],
      [
        'Change the surface',
        'Use an OpenAI-style client for generation or a NIM-style client for an eligible video task. Normalize protocol framing and compare the task result. Exercise polling, retrieval, cancellation and error reporting separately.',
      ],
      [
        'Change the machine',
        'Replay under pressure on a held-out target. Record cold start, tail latency, peak live bytes and recovery. Feed the first failure back to the contract owner and preserve the workload for the next candidate.',
      ],
    ],
    code: `Release check
Same request     → same observable contract
New deployment   → revalidate assumptions
New optimization → rerun held-out workloads`,
    source: 'docs/architecture/decisions/usage.md',
    proof:
      'An in-process route passing with a fixture leaves an external client and real weights untested. Record the exact path, model, provider and device for every performance claim.',
    status: 'Design',
  },
]
