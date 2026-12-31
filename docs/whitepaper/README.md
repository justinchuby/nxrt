# Designing for continuous optimization

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-30T22:35:26-08:00`

*A white paper on agent-driven software engineering and the architecture of NXRT*

**Working draft**

## Abstract

When several AI agents can change a system at once, what lets their
improvements add up? We propose treating software development as constrained,
multi-objective optimization. Contracts define which changes are admissible.
Architecture divides the search among agents and makes some forms of
complexity expensive. Evaluation tells us which candidates deserve to survive.

NXRT gives this argument a practical test. It is also a product with an
independent purpose. A developer should be able to bring a model to different
machines without rewriting its meaning for each one. That goal forces us to
answer the same question at two different times. During development, which
implementations can an agent replace? During inference, which implementations
can the runtime select?

## Outline

### Part I · How to build a system that can keep improving

1. [The program is the search space](01-search.md) — What changes when
   generating another implementation becomes cheap?
2. [Contracts define the limits of autonomy](02-contracts.md) — Which
   obligations are absolute, and how does architecture constrain complexity?
3. [What counts as an improvement?](03-evaluation.md) — How do we compare
   candidates, catch overfitting and evaluate the evaluator?
4. [Two loops of development](04-evolution.md) — How can agents work
   independently, and when should we change the boundaries themselves?

### Part II · NXRT as a product and a test of the method

5. [One model, many executions](05-portability.md) — What should a model
   author be able to take from one machine to another?
6. [The cost of a prepared call](06-execution.md) — What can we settle
   before a request arrives, without imposing a compiler on every backend?
7. [State outlives a call](07-state.md) — What must remain true when a
   request branches, moves or fails?
8. [Scheduling a changing machine](08-scheduling.md) — Who decides what
   happens next when several models share a device?
9. [What would convince us?](09-evidence.md) — What do two engineering
   investigations establish, and how could the development thesis fail?

For a worked example that crosses all five product chapters, follow
[a coding assistant from package selection to a resumed call](../architecture/decisions/README.md#one-request-across-all-six-decisions).
The [technical notes](../architecture/decisions/README.md) explain the
alternatives, failure paths and evidence behind each decision.

Each chapter stands on its own. For a product-first reading, start with
[chapter 5](05-portability.md). For implementation boundaries, see the
[runtime architecture](../architecture/RUNTIME_ARCHITECTURE.md). The paper
distinguishes design goals, examples, and observations from particular builds.
It makes no claim that agent-driven development has already outperformed a
controlled alternative.
