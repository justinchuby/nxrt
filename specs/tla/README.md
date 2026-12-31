# Executable protocol contracts

What happens if the scheduler picks the slower GPU, an execution is cancelled
while DMA is still writing, or an isolated rank returns after a retry?
The optimizer chooses among legal plans. A protocol defines which transitions
must stay legal regardless of the optimizer. TLC explores interleavings in
finite models. Rust tests separately check implementation behavior.

```mermaid
flowchart TD
  D["Observable contract and assumptions"] --> M["Bounded state machine"]
  M --> T["TLC checks all reachable choices"]
  M --> N["Remove one protection"]
  N --> C["Require the named counterexample"]
  D --> R["Implementation and fault tests"]
  R --> E["Lossless events where instrumented"]
  E --> I["Independent replay against the action map"]
  T --> G["Review evidence and remaining assumptions"]
  C --> G
  I --> G
```

## What the models cover

The first three protocols have [revision 2 trace mappings](REFINEMENT.md).
Their [event vocabulary](../../crates/nxrt-protocol-trace/src/event.rs) and
independent replay checks exercise concrete code. Other models specify
bounded design obligations. A test of a related implementation is useful
evidence but does not establish trace conformance for a new model.

| Model | What must survive every choice | Boundary |
| --- | --- | --- |
| [PressureProtocol](PressureProtocol.tla) | Charge before grant, claim once, preserve capacity across cancellation, reclaim and reconfiguration | Host ledger with fixed charges and variable tickets. No scheduling latency guarantee. |
| [BufferOwnership](BufferOwnership.tla) | Detaching a handle or requesting abort retains all active leases until transport completion | Finite read/write assignments and allocation generations. Completion evidence comes from the backend. |
| [CollectiveOrdering](CollectiveOrdering.tla) | Within each group, ranks submit compatible prefixes, honor skips and freeze submission on abort | Two overlapping groups and a frozen epoch. Completion is local. |
| [StateTransaction](StateTransaction.tla) | A successful turn publishes a complete group and output against its original generation. Abort clears its previews. A fork observes a stable snapshot. | Two optimistic writers, three coupled members, one child and one rewind. No byte-level COW or external irreversible effects. |
| [ResourceAdmission](ResourceAdmission.tla) | A partial grant leaves a path to completion across **both** devices | Two finite clients. Each may preempt once after an external checkpoint. |
| [KvAdmission](KvAdmission.tla) | Some remaining request can drain and a real grant stays enabled | Fixed pool, known peaks, monotone prefill and decode, release on completion. |
| [CoResidency](CoResidency.tla) | A pinned model stays loaded, service requires residency, an eviction follows retirement | Whole models with private arenas and finite queues. This policy would be too restrictive for separately retained state. |
| [HeterogeneousDispatch](HeterogeneousDispatch.tla) | Each contribution has one owner, executes on an eligible replica within lane capacity and is combined once | Three contributions and three devices within one epoch. Queue costs and numerical reduction order are outside the model. |
| [PlacementMigration](PlacementMigration.tla) | Joining a speculative copy protects it from cancellation. Publish only ready weights. Keep old readers alive. | One immutable contribution, two users, one optional transfer and one table change. |
| [DistributedEpoch](DistributedEpoch.tla) | After fencing, ignore old results. Require actual completion or physical isolation before reuse. | Two ranks, one failover and disjoint retry storage. No failure detector or time bound. |

### Read a counterexample

Two clients can each fit alone. Device A has two units and B has three.
One client takes all of A and needs one unit of B. The other takes all
of B and needs one unit of A. Both grants respect local capacity. Neither
client can finish. Removing the joint check in `ResourceAdmission` must
expose this state. With more clients, search for a complete feasible drain
order before generalizing this two-client rule.

The same distinction applies to safety and progress. `ProgressPossible`
checks the next opportunity. `Drains` checks eventual completion under
weak fairness for finite work. Weak fairness requires a continuously
enabled action to eventually run. It gives no wall-clock deadline or
fairness between tenants in an open workload. Terminal stuttering is
legal, so configurations disable TLC's generic deadlock test and specify
progress explicitly where claimed.

### State and recovery

```text
begin at generation 0 ── stage cache, RNG, recurrence ── publish together at 1
       │                                                        │
       └── another writer still holds generation 0              │
                                      rewind to initial data at 2
                                                  │
                   old writer tries to commit ────┘  reject stale base
```

Restoring equal data cannot revive stale write authority. A rewind leaves
previously committed output history intact. A provisional stream belongs
to its turn until commit or abort. The model assumes an enabled writer
eventually commits or aborts. Compare [session semantics](../INFERENCE_METADATA.md#state-and-transactions)
and [the turn implementation](../../crates/nxrt-engine/src/pipeline/turn_transaction.rs).

### Placement and failure

A load balancer can choose **any** compatible replica. Benchmark the cost
of that choice separately. The [placement design](../../docs/architecture/decisions/moe.md)
explains the optimization problem. A transfer must finish or fail under
the model's fairness assumption. A joined demand takes the old path on
failure. Cancellation keeps the source and destination charged until the
copy settles. Submitted readers must eventually return.

```text
old rank      submit ────── partition ─────────────── late completion
coordinator                  fence → retry elsewhere      │
publication                  old authority revoked ◄──────┘ reject
old storage   held ──────────────────────────────────────► retire
                       completion or physical isolation required
```

The previous fixed-time failure model assumed a dead device stopped
immediately. Here a fence revokes publication authority without assuming
the remote device has stopped. After a fence, eventual retirement assumes
survivor completion and completion or isolation of the partitioned rank.
Restart, retry publication and retirement also require weak fairness.
A timeout alone never supplies isolation evidence. The models check
different slices of the protocol. Their composition still requires tests.

## Run and extend

Use Python 3, Java 21 and the [TLA+ 1.8.0 release](https://github.com/tlaplus/tlaplus/releases/tag/v1.8.0).
The [CI workflow](../../.github/workflows/protocol-models.yml) pins the jar digest.
Run from the repository root.

```sh
export TLA2TOOLS_JAR=/path/to/tla2tools.jar
specs/tla/check.sh StateTransaction DistributedEpoch
TLC_WORKERS=2 specs/tla/check.sh
cargo test --locked --lib --tests -p nxrt-comm -p nxrt-memory-governor -p nxrt-protocol-trace
cargo test --locked -p nxrt-engine --lib -- pipeline::workflow::tests pipeline::turn_transaction::tests
```

Set `JAVA_BIN` to override Java. Each check runs in a temporary directory.
The [runner](check.py) requires a positive configuration and a negative
control for each module. The two unguarded configurations remove admission
or eviction guards. Other controls mutate one exact source fragment in
a private copy. A missing guard, a surviving mutant, a syntax error or an
unexpected violation fails the check. Review the offending trace before
changing a property. Preserve a concrete regression in the owning crate
when the trace is reachable in the implementation.

When adding a protocol, specify its bounds, atomic steps, environmental
assumptions, safety and progress claims. Add a named negative control.
Document the linearization points and independent evidence in the
[refinement contract](REFINEMENT.md) before claiming implementation coverage.
