# State and transactions

**Target contract · v3** · [Core](../INFERENCE_METADATA.md)

A slot entry contains a qualified opaque `type` and `initial`. A `required`
value comes from the caller. `empty` or `zero` requires a constructor
supported by the type and bound graphs. A host may construct a fresh bundle
for a call or accept a caller-owned bundle for reuse across programs.
Live handles and device resources never appear in the document.

Split a qualified opaque type at its final dot into the ONNX opaque
domain and name. Require both parts and exact agreement with the graph.
Type equality alone never establishes that two live resources can alias.

A component binds a slot by its logical name to `{input, successor?}`.
The input consumes the current value. Omitting the successor requires a
proven read-only use. A successor port must produce a compatible descendant
of that input. On success later steps see the candidate. Reject conflicting
writers without an ordering edge and duplicate ordinary bindings of slot
ports. An untaken branch preserves the incoming version.

The graph defines the transition. Storage, packing and physical placement
belong to the provider. Ordinary tensors crossing a graph boundary keep
their actual tensor ABI. Use ordinary dataflow and loop carries for these
values. An importer may wrap a proven transition in a typed graph. It must
preserve observable semantics or decline conversion. Never infer roles from
a filename, port spelling or matching dimensions.

For graph-visible histories, follow the [tensor feedback rules](../contracts/TENSOR_STATE_BINDING.md).
Track derived state against its source version. A consumer's rollback cannot
truncate an unrelated read-only source. Reclaim history only after proving
that no branch, checkpoint, in-flight reader or promised recovery needs it.
Resolve actual recoverable cuts at runtime. A group declaration alone does
not authorize truncating a recurrent matrix or rewinding an external effect.

A group names a nonempty `members` list of slots. A slot belongs to at most
one group. An ungrouped slot is an independent singleton with no fork
permission. It can be checkpointed and restored if the provider supports
those operations. Optional `fork`
defaults to false. Optional `recover_with` lists groups that must restore
with the requesting group. Follow outgoing edges transitively. If A
lists B and B lists nobody, restoring A includes B and restoring B alone
is allowed. Declare reciprocal edges for inseparable recovery. Permission
does not guarantee availability. Fork, restore or checkpoint must check
all participating live resources and effects before changing any of them.
Checkpoint and restore both take the outgoing recovery closure at one
consistent cut. Reject an incomplete or incompatible snapshot before
mutation. Fork takes the same closure and requires fork permission on
**every** included group. A fork of A cannot acquire B by implication
when B denies fork. Forking B alone does not pull in A. For a cycle,
all members must pass. Later writes must be isolated. Ordinary read-only
sharing of immutable data grants no fork or mutation authority.

One program invocation is one turn. Record its input versions, affected
effect domains and output baselines. Serialize conflicting access or
validate generations at commit. Atomically publish the final selected
successors and outputs once. On abort discard all candidates and preserve
the committed baseline. Calls share the enclosing transaction. A group
or nested function introduces no implicit commit. Retain in-flight storage
until actual completion or isolation, including after cancellation.

Resolve effects from trusted contracts and order them per domain. Reject
a retry, speculative path or transactional call that cannot preserve
those effects. Irreversible external actions require an explicit supported
delivery contract outside the atomic turn. They cannot be undone by
restoring a tensor. See the [bounded transaction model](../tla/StateTransaction.tla).
