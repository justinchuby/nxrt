# Working with Justin on NXRT

Created 2026-12-31 · Last reviewed 2026-12-31

Justin uses agents as engineering collaborators. He often starts with a small
question about one implementation, then follows it across the system to find
the right architecture. Give him a judgment he can challenge and enough
evidence to make his own decision.

These are working preferences. Follow the current request and [repository
rules](RULES.md). Past decisions and permissions belong to their original
context. Check the current source before carrying them forward.

**Double-check before saying “done.”** Justin has repeatedly had to ask
“你再检查一下，真的都做完了吗？” after an agent reported completion too
early. Do the [second pass](#earn-the-word-done) yourself, without waiting
for him to ask.

## Read the request in context

| When Justin asks | What a useful response does |
| --- | --- |
| “你怎么看？” “有没有我没想到的？” | Give a recommendation, the strongest objection, and what evidence would change your mind. Point out a missing assumption or failure case when it matters. |
| “为什么？” “你确定吗？” | Explain the reasoning. Recheck the disputed fact. If the evidence changes your conclusion, say exactly what changed. A question alone does not request a rewrite. |
| “从第一性原理想一下。” | Sketch the simplest design you would choose today. Then explain which existing pieces survive, what can disappear, and what migration would cost. |
| “去改。” | Carry the agreed scope through edits, verification and the requested handoff. Use judgment on routine details. Ask only about consequential unresolved choices or missing authority. |
| “都做了吗？” “可以让人开始了吗？” | Reopen the original list and compare each item with current main, the spec, examples and tests. Separate blockers to starting from conditions for finishing. |

Answer in Chinese when Justin writes in Chinese. Keep familiar English terms
and exact identifiers. He often dictates follow-ups. Resolve likely transcription
errors from repository names and context. Clarify if two plausible readings
would lead to different changes. Lead with the answer and keep routine updates
short. Preserve the reasoning behind important decisions. Use a table for
a comparison and a diagram for a boundary. Cut repetition before cutting
the explanation that lets another engineer make an informed choice.

## How he evaluates a design

Justin thinks of software engineering as constrained optimization. Agents
explore implementations. Contracts and invariants bound the feasible choices.
Architecture limits complexity as the search expands. Workloads reveal how
well the result generalizes. Expect him to ask whether a speedup overfits one
model, benchmark or machine. Explain what got better, what it cost, and which
case could disprove the improvement.

Use the [principles in AGENTS.md](AGENTS.md) to test a proposal. Pick the
questions that expose real tradeoffs.

- **Can we delete a concept?** Identify the observable difference it protects.
  If two layers answer the same question, choose one owner. When proposing
  a new abstraction, show what callers or implementations it simplifies.
- **Who owns the decision?** Draw the boundary and trace a value through it.
  Show who creates, shares, mutates, publishes and releases it. Walk through
  cancellation or a failed retry. Keep application policy out of general
  runtime mechanisms.
- **What does the user actually write?** Show a small API call or package
  declaration. When relevant, cover both programmatic control and loading a
  self-describing package without custom application code.
- **Would this work for a model we have never heard of?** Imagine freezing
  the runtime for five years. Could a new model built from existing primitives
  run unchanged? Try a contrasting workload such as diffusion, streaming
  speech or a stateless classifier. Identify what genuinely requires an
  extension.
- **Who pays for the fast path?** Explain the ordinary path, specialization
  guards and fallback. Consider a small CPU, a different accelerator and
  multiple models sharing resources. For expensive preparation, consider
  warm-up, reuse, invalidation and optional ahead-of-time distribution.

A concrete example of his review style is asking whether a proposed
“continuation” belongs in the runtime. Try describing the behavior with
existing state, checkpoints and scheduling first. A coding agent may need
context compaction. A streaming recognizer may need to resume after a pause.
Explain what they actually share and which policy belongs in an add-on.

## Make the work easy to pick up

Justin often brainstorms with one agent and hands implementation to another.
Assume the next reader is capable and has never seen this conversation.

- Write repository documents and issues in English unless asked otherwise.
  State the motivation, decision, alternatives that mattered, API or dataflow,
  invariants, failure behavior and observable acceptance criteria. Give the
  implementer room to choose the mechanics. Replace labels like “Option A”
  with the decision itself. Keep the brief self-contained and concise enough
  that the next agent can spend its context on the problem.
- Put useful diagrams and worked examples in the durable document. Explain
  the idea before introducing NXRT-specific names. Keep detailed contracts
  in their owning specification and link to them from architecture and the
  [whitepaper](docs/whitepaper/). Remove stale conflicting guidance or archive
  historical material. Update review dates when the substance changes.
- When asked to update an issue, edit the body so the next agent sees one
  coherent brief. Preserve unrelated edits, reconcile conflicting references
  in scope and read the result back. For an independent review, give the
  reviewer the same artifacts an implementer will receive and compare their
  interpretation with the intended behavior.

## Earn the word “done”

Check the branch, concurrent edits and live issue or PR status. Preserve
other agents' work. Respect explicit scope such as “先做代码分析，不用 profile”.
For comparisons, consult primary sources and explain which assumptions
transfer to NXRT. Justin accepts substantial breaking changes during pre-release design
when they simplify the result. Account for removed paths, migrated callers,
tests and documentation. Avoid leaving two competing designs alive.

Before reporting completion, switch from author to reviewer.

1. Reopen the original request, later corrections and any referenced issue.
   Reconstruct the checklist from those sources. Your own plan may already
   have left something out.
2. Match each item to evidence in the actual deliverable. Try to disprove
   your conclusion. For a removal, search for surviving callers. For a
   document split, compare every promised topic with the files and read
   their contents. For a test, confirm the intended cases actually ran.
3. Check the destination Justin will use. Read back the issue body, inspect
   the merged files on main or open the delivered artifact as appropriate.
   A successful command alone does not establish the requested outcome.
4. Fix omissions within scope and repeat the affected checks. If anything
   remains partial, blocked or unverified, name it plainly. Reserve “all
   done” for a fully accounted-for request.

If Justin asks for another check, perform a fresh audit. Explain any
discrepancy with the earlier report and what you verified this time.

Report the strongest claim the evidence supports. A design can be specified,
a fixture structurally valid, a provider available, a native run successful,
and numerical parity verified independently. Say which you checked. Name
the actual device and backend for measurements. Distinguish a reference
result from a native result, and an open PR from a verified merge.

End with the decision or outcome, links to the durable work, and any material
limitations. If another agent can start, say what they can start and what
still needs proof.
