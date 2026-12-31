const arch = 'docs/architecture/',
  wp = 'docs/whitepaper/',
  spec = 'specs/inference/'
const runtime = arch + 'RUNTIME_ARCHITECTURE.md',
  gen = spec + 'examples/generate.yaml',
  state = spec + 'STATE.md'
const v3 = 'examples/inference_metadata/v3/'
function page(chapter, id, title, lead, why, code, trace, proof, source, status = 'Design') {
  return { chapter, id, title, lead, why, code, trace, proof, source, status }
}
export const philosophy = [
  page(
    1,
    'inside',
    'Inside Inference',
    'Three agents make the same model faster. Which change should we ship?',
    'One rewrites a kernel. Another keeps its inputs. A third moves preparation into model load. All three win the benchmark. Only a complete workload tells us what they cost.',
    'Three proposals for one runtime\n\nKernel    less compute per call\nCache     fewer repeated reads\nPrepare   less work after loading',
    [
      [
        'Kernel',
        'Try a legal shape outside the benchmark. One wrong result disqualifies the patch.',
      ],
      ['Cache', 'Run two users in sequence. Reuse must preserve isolation.'],
      ['Prepare', 'Time a single cold invocation. Preparation can consume the entire saving.'],
    ],
    'Commit to invariants and the unit of measurement before an agent starts searching.',
    wp + '01-search.md',
    'White paper',
  ),
  page(
    1,
    'feasible',
    'What may change?',
    'Let P be an implementation. Its legal replacements are the programs that satisfy every applicable contract.',
    'Consider a KV cache shared across sessions. Repacking a page can be legal. Letting a second conversation observe its contents violates the contract even if it saves a copy.',
    'F(A,C) = { P ∈ P(A) |\n  for every contract i\n  and every workload w in Dᵢ,\n  Cᵢ(P,w) holds\n}',
    [
      [
        'Domain',
        'Define Dᵢ explicitly. Include empty prefixes, forks, old readers and cancellation where supported.',
      ],
      ['Invariant', 'After an aborted turn, the next call sees the last committed prefix.'],
      ['Search', 'Compare contiguous and paged stores only after both preserve the invariant.'],
    ],
    'Keep an old reader alive during append. A fast implementation that changes its answer is outside F.',
    wp + '01-search.md',
    'White paper',
  ),
  page(
    1,
    'objective',
    'Which speed matters?',
    'A static plan costs 120 ms to prepare and 2 ms per call. An eager path costs 5 ms per call. How often will this model run?',
    'Compute total time over the actual deployment lifetime. These illustrative costs put the break-even point at forty calls.',
    'minimize over P ∈ F\n  E[w ∼ D] loss(P, w) + λ Ω(P)\n\nprepared    120 + 2n ms\neager             5n ms',
    [
      [
        'One call',
        '122 ms against 5 ms. A cold command-line tool pays for preparation immediately.',
      ],
      ['Forty calls', 'Both paths cost 200 ms. Check peak memory before choosing.'],
      ['A thousand', '2,120 ms against 5,000 ms. A resident worker can amortize the preparation.'],
    ],
    'If memory has a hard ceiling, reject an oversized plan before scoring latency.',
    wp + '01-search.md',
    'Simulation',
  ),
  page(
    2,
    'contracts',
    'Architecture shapes the search',
    'A second device wants a different cache layout. Where should the next agent make that change?',
    'A public shape for private storage couples every exporter to every new device. An opaque value leaves storage choices local while explicit graph operations preserve observable effects.',
    'Contract    read a particular version\nVariable    page size and packing\nPenalty     new dependencies across layers',
    [
      [
        'Constraint',
        'Keep a new layout invisible to callers that use opaque state. Tensor ports still honor their declared ABI.',
      ],
      [
        'Regularizer',
        'Ω(P) can penalize duplicated rules or a provider dependency in the application SDK.',
      ],
      [
        'Review',
        'When a new effect cannot be expressed, review the contract separately from the performance patch.',
      ],
    ],
    'Can a provider change its page size while leaving the model package and caller unchanged?',
    wp + '02-contracts.md',
    'White paper',
  ),
  page(
    2,
    'overfit',
    'Software can overfit',
    'A patch wins short prompts and loses long ones. The benchmark became part of the implementation’s training environment.',
    'Keep a second population of workloads away from the search loop. Change shapes, devices, concurrency and the sequence of requests.',
    'Illustrative p99 latency     A       B\nVisible · short            8 ms    4 ms\nHeld out · long            9 ms   23 ms\n\nRequired p99 ≤ 12 ms per population',
    [
      ['Visible', 'Candidate B halves visible latency. The search loop will favor it.'],
      [
        'Held out',
        'B violates the tail budget for long prompts. A better average cannot repair a failed requirement.',
      ],
      [
        'Next search',
        'Add the discovered case as a regression test. Preserve a fresh holdout for the next evaluation.',
      ],
    ],
    'Check end-to-end latency, including model load and any copies that moved outside the measured kernel.',
    wp + '03-evaluation.md',
    'Simulation',
  ),
  page(
    2,
    'loop',
    'Agents optimize the program',
    'A human specifies what must hold. Agents search independently. The evaluator must test their combined result.',
    'Suppose one agent caches packed weights and another retains a replay workspace. Each fits the device when tested alone.',
    'Human    contracts + workload mix\nAgents   packing / reuse / scheduling\nBuild    combined candidate\nGate     correctness → cost → holdout\nReview   accept, reject or revise scope',
    [
      ['Propose', 'Give each agent an interface, a budget and an evidence requirement.'],
      [
        'Compose',
        'Run both changes together. The packs and workspace can now compete for the same grant.',
      ],
      [
        'Learn',
        'A failed admission becomes a test. Keep an explicit human decision for changing the product budget.',
      ],
    ],
    'Record the rejected workload and the version of the evaluator so the decision can be reproduced.',
    wp + '04-evolution.md',
    'White paper',
  ),
  page(
    3,
    'purpose',
    'Any Model, Anywhere',
    'NXRT is both a runtime people can use and a place to test this method of engineering.',
    'Compare generating the next token with generating an image. Both need typed values, reusable component calls and decisions about progress. Only one needs a next-token policy.',
    'Author once. Specialize many times.\n\nPackage      portable intent\nProvider     legal implementations\nRuntime      choices under live constraints',
    [
      [
        'Any model',
        'Put model-specific progress in a workflow or explicit caller. Keep token policy out of the session.',
      ],
      [
        'Anywhere',
        'Specialize graph regions when the target is known. Revalidate guards when inputs or resources change.',
      ],
      [
        'Small core',
        'A classifier can invoke one graph without paying for dialogue history or a serving queue.',
      ],
    ],
    'Remove generation support from a build. A bare tensor graph should still have a usable execution path.',
    wp + '05-portability.md',
  ),
  page(
    3,
    'architecture',
    'Follow one request',
    'A request to generate an image enters through an application contract. The runtime discovers which graph to call next and which provider can execute it.',
    'Follow an encoded prompt into the denoiser. The conditioning tensor can outlive both the encoder call and its temporary workspace.',
    'Application → optional Model Host\n            → Engine / task driver\n            → Workflow Runtime\n            → component sessions\n            → provider regions\n            → completion and publication',
    [
      [
        'Resolve',
        'The Engine resolves the selected entrypoint. The driver adapts the request to the program’s typed inputs.',
      ],
      [
        'Prepare',
        'Each session keeps a source graph. Providers prepare eligible regions privately.',
      ],
      [
        'Admit',
        'The scheduler chooses ready work under Resource Manager grants. It cannot override the program’s dependencies.',
      ],
      [
        'Complete',
        'Provider completion permits dependent reads. The enclosing turn controls which outputs become visible.',
      ],
    ],
    'Trace the lifetime of conditioning after encoder retirement. The next call must still have valid input.',
    runtime,
  ),
  page(
    3,
    'scope',
    'Enter at the right layer',
    'The same component can serve a graph caller, an embedded app and a managed server. They need different amounts of orchestration.',
    'Keep the core small. Make capabilities composable. Pay only for what you use.',
    'Graph caller   → session\nApplication    → driver → workflow → sessions\nServer adapter → host → driver → workflow → sessions',
    [
      [
        'Session',
        'A graph caller supplies inputs and explicitly consumes results, including named state successors.',
      ],
      [
        'Application',
        'A packaged entrypoint can resolve assets and run the workflow without application-specific graph wiring.',
      ],
      [
        'Managed',
        'A host coordinates worker ownership across requests. The network adapter owns transport framing.',
      ],
    ],
    'Run the same component directly and through a package. Compare identical bindings before attributing a difference to a kernel.',
    arch + 'decisions/hosting.md',
  ),
]
export const application = [
  page(
    8,
    'sdk',
    'What does load buy you?',
    'An ApplicationModel gives a caller a way to inspect supported tasks and select an entrypoint before starting work.',
    'The package can advertise completion as optional. A runtime without that driver may still offer the typed generate_ids program.',
    'generate_ids:\n  program: generate\ncomplete:\n  program: generate\n  contract: org.example.completion@1\n  requirement: optional',
    [
      [
        'Inspect',
        'Read the package declarations. A graph named decoder does not establish a text API.',
      ],
      [
        'Resolve',
        'Check the requested contract version, driver and tokenizer asset. Report why an advertised task is unavailable.',
      ],
      [
        'Invoke',
        'The task driver adapts application inputs. The workflow binds named component calls.',
      ],
    ],
    'Remove the optional completion driver. Only expose entries whose independent requirements still hold.',
    gen,
    'V3 design',
  ),
  page(
    8,
    'host',
    'Who owns a loaded model?',
    'A direct caller can own one model. A chat client and an HTTP service can also share managed workers through nxrt-serving.',
    'The Model Host coordinates loaded entries and their leases. A Resource Manager can span several hosts and direct callers. Model identity alone grants no conversation access.',
    'Caller       direct or managed\nModel Host   registry, workers, leases\nManager      shared resource authorities\nAdapter      HTTP framing and disconnect policy',
    [
      ['Direct', 'Bind the shared resource scope before paying for expensive model assets.'],
      [
        'Host',
        'Acquire a model entry and a worker. Keep mutable state scoped to the authorized interaction.',
      ],
      [
        'Shutdown',
        'Stop admission, resolve outstanding work and release leases only when it is safe.',
      ],
    ],
    'Close one client during an active request from another. The shared worker must outlive its remaining borrowers.',
    arch + 'decisions/hosting.md',
  ),
  page(
    8,
    'abi',
    'What crosses a language boundary?',
    'A Swift caller wants transcription. A graph tool wants named tensors. Give each binding the public operations it needs.',
    'Language adapters can wrap opaque C handles in native ownership types. Task semantics belong with the shared driver so clients agree about cancellation and results.',
    'Swift / Kotlin     native task surface\nC boundary         handles, values, errors\nRust driver        task semantics\nSession surface    lower-level graph calls',
    [
      ['Start', 'Validate the task and prepare the live run before handing control to producers.'],
      [
        'Borrow',
        'Tie returned buffers to their leases. A pointer does not communicate how long its storage remains valid.',
      ],
      [
        'Finish',
        'Map cancellation, terminal outcome and error detail into the language surface. Release owned handles once.',
      ],
    ],
    'Hold a result while dropping the caller. Verify that the documented owner still protects the bytes. Check each binding’s actual export inventory separately.',
    arch + 'SDK_DESIGN.md',
  ),
]
export const historyPages = [
  page(
    9,
    'state',
    'Where is the conversation?',
    'Follow one history from the V3 generation example. The function knows it as cache. The package calls it history. The graph receives past and returns present.',
    'These three names serve different owners. The function can be reused, the caller can keep a live conversation, and the provider can change storage independently.',
    'state:\n  history: {type: pkg.nxrt.state.KVCache, initial: empty}\ncomponents:\n  decoder:\n    graph: graphs/decoder.onnx\n    slots:\n      history: {input: past, successor: present}',
    [
      [
        'Resolve',
        'The generate call binds step to decoder and cache to history. Check the graph’s opaque type and successor relationship.',
      ],
      [
        'Initialize',
        'An empty initial value needs a supported constructor. A caller may also supply an authorized live bundle. Handles never travel in YAML.',
      ],
      [
        'Advance',
        'The next step sees the candidate present. The program invocation publishes its final selected successors and outputs together.',
      ],
    ],
    'Try binding present to an unrelated resource of the same type. Type equality alone cannot prove descent.',
    gen,
    'V3 design',
  ),
  page(
    9,
    'pages',
    'Where do the pages go?',
    'Keep history, past and present exactly as authored. The session can accept a provider that reads paged KV directly. No page table crosses the application interface.',
    'The graph fixes which version attention reads. The provider decides how to find each row. That separation lets the same opaque graph use a contiguous bank or a page pool.',
    'V3 binding · generate.yaml\nhistory: {input: past, successor: present}\n\nIllustrative graph · pkg.nxrt.state\nv1 = KVAppend(past, K, V)\ncontext = KVAttention(Q, v1)\npresent = v1',
    [
      [
        'Bind',
        'Resolve decoder.slots.history against the typed ports. The workflow passes an opaque value. No page size or physical address enters the program.',
      ],
      [
        'Claim',
        'The session checks the region, including old readers and the successor. A provider may combine append and attention if both version contracts survive.',
      ],
      [
        'Read',
        'A paged store translates logical blocks to physical slots. Move A and B and follow the table. Existing readers must retain their valid mapping until completion.',
      ],
      [
        'Compare',
        'The CPU 32K test compares direct paged and contiguous programs against tensor lowering across three calls. It checks context, logits, score and exported KV.',
      ],
    ],
    'The CPU test validates those graph paths. It does not establish V3 package support on every provider. If native execution is unavailable, require a checked lowering or refuse.',
    arch + 'STATE_OPERATORS.md',
    'Design + CPU evidence',
  ),
  page(
    9,
    'handoff',
    'Two sessions, one prefix',
    'A prefill session returns a named successor. A decode session can consume it if the binding, state contract and live store are compatible.',
    'The bare caller explicitly selects the returned value. A managed workflow can wire it through a slot. Neither path infers compatibility from a port name.',
    'Bare call      past v0 → prefill → present v8\nNext call      past v8 → decode  → present v9\nManaged path   one slot carries the selected value',
    [
      [
        'Import',
        'For an external TensorScatter or Concat pattern, prove positions, masks, collisions and every observed result. Otherwise keep the tensor ABI.',
      ],
      [
        'Handoff',
        'Validate provenance, access and representation. Retain the backing through the last consumer, even if the prefill session closes first.',
      ],
      [
        'Mismatch',
        'Use an explicit supported conversion or decline. A typed tensor cannot silently become an opaque handle.',
      ],
    ],
    'Close prefill, then decode with the retained prefix. Compare against a single-session reference including a reader of v8.',
    arch + 'decisions/state.md',
  ),
  page(
    9,
    'fork',
    'May a second agent branch?',
    'The generation example grants fork permission to the conversation group. This authorizes a request. The store must still prove it can isolate later writes.',
    'Two branches may share sealed pages and immutable weights. A partially filled shared tail requires protection before either writer appends.',
    'groups:\n  conversation: {members: [history], fork: true}\n\nExample fork\nA reads prefix P + tail 7\nB reads prefix P + private tail 8 after write',
    [
      [
        'Authorize',
        'Follow recover_with transitively. Every group in the outgoing closure must allow the fork. Reject before mutation if any member cannot participate.',
      ],
      [
        'Isolate',
        'Share sealed pages where supported. Copy the mutable tail before a conflicting write, or use an eager private copy.',
      ],
      [
        'Retire',
        'Keep pages pinned while another branch, checkpoint or in-flight command can still read them.',
      ],
    ],
    'Force a page limit on branch B. A must retain its exact prefix and the last committed cut must remain recoverable.',
    state,
    'V3 design',
  ),
  page(
    9,
    'speculate',
    'Who accepts a draft?',
    'The speculation interface names a proposer and verifier. The program emits verified.tokens. A fast provider still owes the caller the declared distribution and state history.',
    'Example 11 delegates accepted-path selection to a component. It does not declare hidden KV slots. A stateful implementation must additionally account for every affected history.',
    'contract: pkg.nxrt.speculation@1\nparameters:\n  proposer: proposer\n  target: verifier\n  vocabulary: {kind: identical}\n  max_proposal_width: 4\n  distribution_preserving: true',
    [
      [
        'Propose',
        'The graph returns draft.tokens. Treat the four-token proposal as private work. The verifier receives both the prompt and the draft.',
      ],
      [
        'Verify',
        'If only A and B survive, do not expose C or D. Resolve correction or bonus sampling and RNG advancement under the selected policy.',
      ],
      [
        'Recover',
        'For a hybrid decoder, truncating KV may leave convolution and recurrent state ahead. Restore and replay the accepted prefix or decline the fast path.',
      ],
      [
        'Publish',
        'Resolve the enclosing turn once. On abort preserve the baseline. A nested call or a state group cannot commit on its own.',
      ],
    ],
    'Reject the entire draft. Compare subsequent outputs and all affected state with serial decoding under the same policy. Check tensor feedback separately in example 20.',
    v3 + '11-speculative-proposer-verifier.yaml',
    'V3 design',
  ),
]
export const resources = [
  page(
    13,
    'schedule',
    'Who can run next?',
    'A workflow can make two component calls ready at once. The scheduler can admit just one. A provider may launch many commands for that call.',
    'These decisions happen at different times. The prepared denoiser can be reused even when the next ready request comes from a speech model.',
    'Program     dependencies and termination\nScheduler   order and admission\nProvider    commands and synchronization\nCompletion  release, next call or publication',
    [
      [
        'Ready',
        'The next solver invocation depends on the guidance result. A deadline cannot bypass this data dependency.',
      ],
      [
        'Admit',
        'A caption call with independent inputs can run first if the live grants and its plan permit it.',
      ],
      [
        'Dispatch',
        'The provider controls queue order and fences inside its region. Other work may overlap where the plan permits.',
      ],
    ],
    'Interrupt between two diffusion iterations. Check that the next denoiser consumes the intended latent exactly once.',
    runtime,
  ),
  page(
    13,
    'budget',
    'Two models, one budget',
    'A Model Host loads speech and image workers into one resource scope. Each requests six units from a shared pool of ten.',
    'An independent counter in each worker would admit twelve. The common authority sees the overlap, including temporary workspaces.',
    'Shared grant     10\nImage in flight   6\nAvailable         4\nSpeech asks       6',
    [
      [
        'Admit image',
        'Bind the scope before loading expensive resources. Account for the resident working set and required peak.',
      ],
      [
        'Wait',
        'The second request cannot spend the same capacity. Choose a smaller valid plan, defer or refuse.',
      ],
      [
        'Release',
        'Completion permits retirement of transient work. Subtract retained weights and state before recomputing available space.',
      ],
    ],
    'Cancel the image turn before the device finishes. A cancellation request alone must not release in-flight bytes.',
    arch + 'decisions/host.md',
    'Simulation',
  ),
  page(
    13,
    'batching',
    'Which request owns row two?',
    'Three independent calls are ready. B finishes. C moves into the vacated row and D joins. C must still read C’s history.',
    'V3 uses independent invocation as the reference. A symbolic batch dimension alone grants no permission to merge calls. The scheduler creates private row selectors only after validating independence.',
    'Example · scheduler-private table\n             row 1   row 2   row 3\ntick t         A5      B8      C2\ncompact        A5      C2       —\nnext step      A6      C3      D1',
    [
      [
        'Prove',
        'Check row independence, valid extents, state correspondence, effect order and a compatible plan. Execute separately when proof is unavailable.',
      ],
      [
        'Compact',
        'Update the mapping from execution rows to invocation-owned state. User write_indices remain ordinary graph inputs. They cannot address another request’s history.',
      ],
      [
        'Dispatch',
        'A trusted lowering passes the private row selector to the kernel. Mask padding and restore each caller’s output order.',
      ],
    ],
    'Run C alone and in the compacted batch. Match its outputs and history, then try to inject a privileged selector through a caller binding. Reject that binding.',
    spec + 'PUBLICATION.md',
    'V3 design',
  ),
  page(
    13,
    'speech',
    'When the reader slows down',
    'SpeechModel::stream receives contiguous mono samples. Recognition can run before EOF. A slow transcript reader changes the available queue credit.',
    'The application transport bounds input and output independently. The model’s acoustic history has a different lifetime from a borrowed transcript packet.',
    'SpeechModel::stream\n  push contiguous samples\n  process a full window before EOF\n  finish → flush new samples once\n\nTransport     drop output lease → return credit',
    [
      [
        'Capture',
        'Choose the maximum window before capture and honor the declared frontend rate and origin. A new stream gets its own history.',
      ],
      [
        'Backpressure',
        'Retaining a lease holds output credit. Drive input and output independently so a blocked producer does not prevent the consumer from draining.',
      ],
      [
        'Resolve',
        'Finish drains. Reconcile provisional output with the terminal outcome. An irreversible audio sink needs committed data or an explicit delivery contract.',
      ],
    ],
    'Hold an output lease until the queue fills, then return it. Check ordered recovery and that finish does not duplicate the final samples.',
    arch + 'STREAMING_WORKFLOW.md',
    'Rust transport + design',
  ),
]
