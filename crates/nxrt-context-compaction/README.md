# Optional context compaction

An application may have more material than its next model call can accept.
This crate selects what to render from an ordered list of segments. It has
no production dependencies. Only the [workflow test](tests/workflow.rs)
uses NXRT Engine.

## Calling the planner

1. Capture the session version and a source revision snapshot. Give each
   segment a stable ID, source, revision, text and retention policy. Put
   material that must stay together in one segment. Reserve space for the
   response before computing the input budget.
2. Pass `compact` a callback that renders **all** pieces exactly as they
   will be submitted and counts tokens with the selected tokenizer. Include
   delimiters, role formatting and special tokens. Render `piece.text()`.
   The original remains accessible for provenance even after summarization.
3. Supply a summarizer for authorized segments. Return `Ok(None)` to
   decline a summary. Keep this callback within the application's trust
   boundary. Bound its execution and output separately.
4. Check `proposal.first_stale(&current_revisions)` before use. If a
   retained source changed, rebuild from the authoritative inputs. Fence
   concurrent edits in the application. Send the full rendered proposal
   against the captured engine version. On a version conflict, reconcile
   with the owning session before replanning.

The planner borrows the inputs. Keep them alive for the proposal's lifetime.
Persist the rendered result and provenance separately if needed. Nothing
here commits a tool effect, changes a model state or releases the caller's
source buffers.

## Selection and provenance

Missing revisions and changed revisions exclude optional segments before
either callback runs. A stale pin fails the plan. Pins are always verbatim.
If the initial render fits, no summarizer runs. Otherwise the planner first
tries permitted summaries, then removes optional segments. Each pass starts
with the lowest priority and breaks ties by original order. A summary must
strictly reduce the full rendered cost. A summary can still be pruned.

`max_evaluations` counts the initial render, each summary attempt (including
declines) and each removal. Each step needs at most one full measurement.
This greedy policy trades search quality for bounded work. Non-additive
tokenization can make an untried subset fit even when the policy fails.
Use the same deterministic renderer and tokenizer throughout a plan.

`pieces()` maps the selected text to its original segment. `omitted()`
reports stale and pruned origins. `new.unchanged_spans(&old)` compares
IDs, source revisions, text and summary output. Ranges index pieces, not
tokens. If the middle changes, identical text after the edit can still
depend on the changed history. Only the engine can authorize KV reuse.

## Native CPU reference workload

Run from the repository root with the pinned Bazel version.

```sh
bazelisk test //:nxrt-context-compaction-tests \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=--nocapture --test_output=all
```

The test uses the checked-in tiny LLM, its tokenizer and a deterministic
extractive callback. It keeps an instruction and target, extracts a keyword
from a trace and drops a low-priority segment. All three specified facts
are checked in each rendered prompt, separately from model output.

|Input|Input tokens|Cached rows|Evaluated rows|Facts present|
|---|---:|---:|---:|---:|
|Original, cold|14|0|14|3/3|
|Compacted, cold|7|0|7|3/3|
|Compacted, after original|7|3|4|3/3|

For the shortened history and its next turn, compare greedy tokens and all
32 model log probabilities with a fresh run (absolute error below 1e-5).
The prior version fails a delayed write. These are fixture counts, with no
claim about production summary quality or end-to-end speed.
