# Execution

**Target contract · v3** · [Core](../INFERENCE_METADATA.md)

A body is an ordered list of steps. The single key of each step names its
operation. Program, function and loop bodies must be nonempty. References are local value
names or typed scalar literals where the expected type is unambiguous.
Nested scopes can read enclosing values. Bindings cannot shadow a visible
name. Independent work can overlap if all observable ordering is preserved.

| Primitive | Meaning |
| --- | --- |
| `sequence` | Execute the enclosed list in order in the current scope. |
| `invoke` | Bind `component`, map input ports to values with `inputs` and output ports to fresh names with `outputs`. Bound state ports are implicit in that call. |
| `branch` | Evaluate scalar Boolean `when` once. Run only `then` or `else`. Each exported `results` entry names a pair of same-type sources in arm order. Unselected writes and effects do not occur. |
| `loop` | Run optional `setup` once, then run `body` while scalar Boolean `while` is true and the completed count is below `limit`. |
| `emit` | Apply a [publication](PUBLICATION.md) operation to a declared `output`. Supply `value` when required by its mode. |

Control operands (`when`, `while`, `limit` and carry bounds) accept a
scalar or a rank-one tensor of exactly one element. Check the actual
extent. Never reduce a batch of predicates implicitly. A loop may name
its zero-based counter with `index`. It binds a fresh, read-only int64
tensor of shape `[1]` in the body only. Check overflow before use.
For example, [guided diffusion](../../examples/inference_metadata/v3/28-sd15-guided.yaml)
uses the same index for schedule lookup, input scaling and the solver.

A loop evaluates the nonnegative scalar integer limit once after setup.
Its `carry` map declares local names with `initial` and `next` references.
The predicate sees the current carry. Each completed iteration selects
all next values simultaneously. The final carry names are visible after
the loop. Zero iterations retain initial values. Validate the carry types
and bounds across every iteration. Loop-local temporaries never escape.

By default, carry shapes are invariant. For a varying extent, declare
`bound: {axis: 1, max: capacity}` on the carry. Resolve the nonnegative
integer maximum once in setup scope. Check the zero-based axis, initial
extent and every next extent. Preserve dtype, rank and other extents.
The next tensor replaces the current one. This rule implies no automatic
concatenation. A prompt can thus be followed by single-token inputs.

`call` is an eliminable reference to a function body. The five primitives
above suffice to execute a fully expanded program. No native executor for
the function is required. See [expansion and substitution](FUNCTIONS.md).

## Bindings and scopes

A plain string in a value position references a name. Boolean and numeric
literals require a unique scalar type from context. Use `{literal: text}`
for string data. Input defaults follow the [fill rules](../INFERENCE_METADATA.md#values-and-components).
Reject out-of-range values and unresolved types. Every invocation binds
all required inputs and every ordinary output exactly once. A graph invocation
may omit a port backed by an overridable initializer verified on the graph.
The graph supplies its original tensor. A separate entry can bind the
same port explicitly for subsequent calls. Every call
binds all formals, publications and returns, including unused results.
An unused result may be discarded after validation. The binding rule
covers authored ports. [Private row selectors](PUBLICATION.md) exist only
in the lowered plan. No authored operand can bind them.

- `sequence` takes a list directly. Definitions remain visible afterward.
- Each branch arm is a list in a fresh scope and may be empty. Resolve
  `results: {name: [then_source, else_source]}` at the two arm exits.
  Only the selected value escapes under the fresh name. Type constraints
  flow both ways across the pair.
- Setup is a step list in a loop-local scope. Its results are visible to
  the limit, initializers, condition and body. Initializers resolve before
  any carry is introduced. The body gets fresh locals each trip. Resolve
  `next` at body exit. Only final carries escape the loop.
- `limit` accepts a nonnegative integer scalar. A bare integer limit is
  int64. Evaluate the bound before the first predicate test, including
  when the condition is false.

## A loop with two kinds of result

In [forecast](examples/forecast.yaml), setup selects zero or the requested
horizon. The zero takes its int64 type from the other arm. Each prediction
becomes both an event and the next frame. A single ordinary return feeds
a downstream summary graph. It creates no event.

For a test double that adds one to both elements and a summary that sums
them, start at `[1, 2]`. Horizon two produces `[[2, 3], [3, 4]]` and score
`7`. Pausing or taking zero steps produces no events and score `3`. In
both cases the summary executes exactly once. The model never sees a
runtime-specific forecast operation.
