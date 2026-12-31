# 3 · What counts as an improvement?

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-30T22:35:26-08:00`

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

## Defend against software overfitting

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

[Contents](README.md) · [Next — Two loops](04-evolution.md)
