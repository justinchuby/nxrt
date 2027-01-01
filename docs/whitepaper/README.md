# Designing for continuous optimization

Created `2026-12-30T22:27:37-08:00` · Last updated `2027-01-01T08:16:08-08:00`

*A white paper on agent-driven software engineering and inference runtime design*

**Working draft**

## Abstract

Suppose that tomorrow an agent can rewrite any module in your system in
an afternoon. What would you want to have written down tonight?

The obvious answer is what the module does. Try handing that description
to a second agent, whose job is to decide whether to accept the rewrite.
It will want to know what callers are entitled to rely on, which users the
rewrite should help, how much memory it may spend, and what evidence would
change your mind. Writing those things down is already an act of design.

**Software engineering is a constrained optimization problem.** The program
is a candidate solution. Agents search for better ones. Contracts define the
feasible set. Architecture shapes which changes can be tried independently,
and how much complexity survives each round. The workloads we reward teach
the optimizer what kind of software to build. They can also teach it the
wrong lesson.

> **Specify the invariants. Make the contracts explicit. Leave the implementation open.**

Part I asks how to organize a search over programs when generating
another implementation is cheap. We use inference examples throughout
because a change that helps one device can easily hurt another. Part II
takes up a concrete design problem. Which choices should developers make
once, and which should the software leave open until it sees a request?

## Outline

### Part I · Software engineering as constrained optimization

1. [What are we optimizing?](01-search.md) — What are the variables,
   constraints and objective function?
2. [Contracts define the limits of autonomy](02-contracts.md) — Which
   obligations are absolute, and how does architecture constrain complexity?
3. [What counts as an improvement?](03-evaluation.md) — How do we compare
   candidates, test real usage and [detect software overfitting](03-evaluation.md#software-overfitting)?
4. [Designing the optimizer](04-evolution.md) — How does an agent learn from a
   failed change, and when should it question the architecture?

### Part II · NXRT as a product and a test of the method

NXRT is an inference runtime for running models across different devices.
Its central portability question is whether a model can bring its own
inference procedure to an engine that has never seen that model family.
[Inference metadata](05-portability.md#who-writes-the-inference-loop)
connects that question to the contracts in Part I.

5. [One model, many executions](05-portability.md) — What should a model
   author be able to take from one machine to another?
   - [5a · From models to applications](05a-applications.md) — Can we swap a
     recognizer without rewriting the caption app?
6. [The cost of a prepared call](06-execution.md) — What can we settle
   before a request arrives, without imposing a compiler on every backend?
7. [State outlives a call](07-state.md) — What must remain true when a
   request branches, moves or fails?
8. [Scheduling a changing machine](08-scheduling.md) — Who decides what
   happens next when several models share a device? What can a runtime
   learn from past expert selections?
9. [What would convince us?](09-evidence.md) — What do two engineering
   investigations establish, and how could the development thesis fail?

For a worked example that connects the product chapters, follow
[a coding assistant from package selection to a resumed call](../architecture/decisions/README.md#one-request-across-the-decisions).
The [technical notes](../architecture/decisions/README.md) explain the
alternatives, failure paths and evidence behind each decision.

### Optional extensions

- [A · Software as a cache of intelligence](extension-a-intelligence.md)
  asks when the cost of discovering a solution can be recovered through
  reuse. A simulated hand and a matrix kernel illustrate different contracts.
- [B · When can the runtime disappear?](extension-b-deployment.md)
  compares a vehicle camera, a downloaded model and an OS scheduling both
  precompiled and dynamically prepared components.

Each chapter stands on its own. For a product-first reading, start with
[chapter 5](05-portability.md). For implementation boundaries, see the
[runtime architecture](../architecture/RUNTIME_ARCHITECTURE.md). The paper
distinguishes design goals, examples, and observations from particular builds.
It makes no claim that agent-driven development has already outperformed a
controlled alternative.
