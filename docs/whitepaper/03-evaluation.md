# 3 · What counts as an improvement?

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-30T23:43:19-08:00`

A laptop application loads a model, answers one question and exits. A server
keeps the same model resident for days. Both teams ask us to make inference
faster. They may rationally choose opposite implementations.

Consider two **illustrative** candidates, ignoring costs common to both.

| Candidate | Preparation | Time per call | Additional resident memory |
| --- | ---: | ---: | ---: |
| A | 20 ms | 5 ms | 0 MiB |
| B | 220 ms | 3 ms | 128 MiB |

B recovers its extra 200 ms of preparation after 100 calls. It wins on elapsed
time after that point if the workload stays stable. On a device where the
extra memory displaces another active model, the simple calculation breaks
down. If it exceeds a hard admission limit, B is ineligible.

## How to win the benchmark and lose the product

Give an agent a benchmark that always makes 1,000 calls per load. It picks B.
Even counting preparation, B takes 3,220 ms against A's 5,020 ms. Run the
benchmark a thousand more times and we can become very confident about
the wrong deployment decision.

Suppose 99 out of 100 launches make ten calls each. One makes 1,000.
We care about elapsed time per launch, with each launch weighted equally.
The difference in milliseconds for a launch of $n$ calls is

$$
T_B(n)-T_A(n) = 200-2n.
$$

The benchmark estimates a saving of 1,800 ms. The average launch makes
19.9 calls, so B **costs an extra 160.2 ms per launch**. Every measurement
was accurate. We silently let the benchmark choose our users.

This is **software overfitting**. Repeated selection rewards whatever
works on the cases the optimizer sees. Even an agent that never reads a
model name can specialize an entire system to the quirks of one test rig.

We can measure the effect on a proposed change. Let $P_0$ be the baseline
and define the cost difference $d(w)=\ell(P,w)-\ell(P_0,w)$. Compare the
average change on development cases with the change on independent cases.

$$
G(P;P_0)=
\overline{d}_{\mathrm{held\ out}} -
\overline{d}_{\mathrm{development}}.
$$

A positive gap means the improvement travels less well than we expected.
With elapsed milliseconds as the loss, the gap is 1,960.2 ms per launch. A gap can also
reflect noise or a shift in workload mix. Break it down by device, shape
and lifetime before blaming the code. A zero gap can describe two equally
bad regressions, so always report both differences.

## What should NXRT learn?

If the application knows how often it will reuse a component, it can supply
that information. If it does not, the runtime might begin with A and pay
for B only when it expects **enough future calls** to recover the remaining
preparation cost. The first hundred calls are already gone. Replaying
recorded sessions with no access to future requests tests whether the
policy could really have made the right decision at the time.

Keeping both paths adds code, memory pressure and tests. This is where the
complexity term in [chapter 1](01-search.md) earns its place. Compare the
adaptive policy with the best simple policy on the same deployments.

## Keep the objectives visible

Start with correctness, isolation, resource limits and declared numerical
behavior. Reject violations. For the candidates that remain, record costs
in units the user experiences.

| User | Measurements likely to change the decision |
| --- | --- |
| Interactive assistant | Cold start, time to first token, resume latency after a tool call |
| Shared server | Throughput under a tail-latency target, peak memory, fairness |
| Streaming speech | Missed deadlines, jitter, cancellation latency |
| Mobile application | Energy per completed task, sustained latency, download size |
| Runtime maintainer | Supported platforms, new dependencies, duplicated rules, diagnostic quality |

A candidate dominates another when it is at least as good on every relevant
axis and better on one. Keep meaningful trade-offs visible. Maintaining a
second implementation also costs review, validation and binary space, so
an extra point on the Pareto frontier does not automatically earn a place
in the product.

## Protect the next experiment

A benchmark rewards a branch keyed on the model's filename. An unfamiliar
model with identical operations gets nothing. Instead, discover the property
that made the optimization legal, such as a compatible packed layout, and
test it on a different model. Also test an almost identical case in which
one precondition fails. This checks where the optimization stops.

Give agents representative development workloads. Reserve independent
workloads, devices and failure cases for validation. Rotate held-out cases
when repeated feedback makes them part of the search. Preserve the same
reference, inputs and precision across comparisons. Report preparation
separately from warm execution, interleave trials and disclose variance.

An agent may discover a defect in the evaluator itself. Review that change
independently and run both implementations under the corrected evaluation.
Otherwise the optimizer can improve its score simply by moving the finish
line.

## Can somebody build the application?

An inference engine can pass every operator test, win a latency benchmark
and still make live captions impossible. Perhaps the only public call
returns text after the recording ends. A faster implementation of that
call leaves the developer stuck.

```text
candidate program ──┬─ correctness   Are the promised results valid?
                    ├─ performance   At what cost on the target?
                    └─ usage         Can a caller complete the task?
                                 ↓
                     evidence for the next experiment
```

A **usage validator** exercises the product through a public contract.
For a promised live-caption interface, delivery before end of input on a
qualifying trace is a feasibility condition. Time to the first useful
caption is an objective. An unfamiliar application's unmet need may instead
be evidence that we should revisit the contract in the outer loop.

A demo we wrote can quietly adapt to our limitations. An existing client
brings expectations we did not choose. Once we tune against its requests,
reserve a different client or workload for the next test of generalization.
[Chapter 5a](05a-applications.md) applies this idea to real protocols.

[Contents](README.md) · [Next — Designing the optimizer](04-evolution.md)
