# 3 · What counts as an improvement?

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-31T07:50:31-08:00`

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

![B saves 1,800 ms on a long benchmark launch but adds 160.2 ms per launch on average in the deployment mix.](figures/benchmark-reversal.svg)

*Figure 3.1 · The ranking reverses when we change the mix of launches.
Both bars use the same scale. Negative values favor B.*

## Software overfitting

The example above shows how a benchmark can misrepresent its users
before an agent has changed a single line. Now let the agent use that
benchmark to decide which changes survive, week after week.

At first it removes work that every caller pays for. Later it moves more
work into startup, retains larger buffers and specializes for the shapes
that happen to appear in the suite. Each patch earns its place on the
same evidence. Eventually the suite gets faster while unfamiliar
workloads get slower. This is **software overfitting**. The optimizer
can learn the peculiarities of a test rig without ever seeing its name.

![Development cost keeps falling. Cost on independent workloads reaches a minimum at candidate four and then rises.](figures/software-overfitting.svg)

*Figure 3.2 · A possible optimization history, drawn for illustration.
The solid line guides selection. The dashed line comes from evaluating
saved candidates independently after the search. We call these workloads
held out because their results were withheld from the optimizer.*

Candidate four looks best in hindsight. If we show the agent the dashed
line and let it choose that candidate, we have used those workloads for
selection too. We need fresh cases to estimate how well the choice travels.

We can measure the effect on a proposed change. Let $P_0$ be the baseline
and define the cost difference $d(w)=\ell(P,w)-\ell(P_0,w)$. Compare the
average change on development cases with the change on independent cases.

$$
G(P;P_0)=
\overline{d}_{\mathrm{held\ out}} -
\overline{d}_{\mathrm{development}}.
$$

A positive gap means the improvement travels less well than we expected.
For Figure 3.1, treating the deployment mix as independent cases gives
a gap of $160.2-(-1800)=1960.2$ ms per launch. We can explain the entire
gap by the different mix of launches. A single gap cannot establish the
repeated selection effect in Figure 3.2. Measurement noise can contribute
as well. Break the gap down by device, shape and lifetime before
blaming the code. A zero gap can describe two equally
bad regressions, so always report both differences.

## Can we defer the choice?

If the application knows how often it will reuse a component, it can supply
that information. If it does not, the runtime might begin with A and pay
for B only when it expects **enough future calls** to recover the remaining
preparation cost. Calls already served by A cannot repay a switch to B. Replaying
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

### Did we learn the benchmark or did the world change?

Save the candidates as the search progresses. Freeze the sequence before
scoring it on independent cases. Two comparisons answer different questions.

| Workloads | What the agents see | What we can learn |
| --- | --- | --- |
| Development suite | Scores and failures throughout the search | Which changes the search rewards |
| Independent draws from the same distribution | Nothing until the search ends | Whether gains survive fresh cases with the same workload mix |
| Deliberately shifted workloads | Nothing until the search ends | How gains change on new devices, shapes or session lifetimes |

Suppose the visible suite improves for nine rounds. If fresh cases from
the same population get worse after round four, investigate selection
on quirks of the suite. If both improve but short sessions regress, look
at the cost moved into startup. The remedies differ. The first finding
calls for a better search and evaluation protocol. The second may justify
a different deployment policy.

Repeat across independent samples and search runs. Keep the reference
and precision fixed, interleave trials and report variability. Once a
result guides a change, reserve fresh cases for the next independent test.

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
be evidence that the contract itself needs review.

A demo we wrote can quietly adapt to our limitations. An existing client
brings expectations we did not choose. Once we tune against its requests,
reserve a different client or workload for the next test of generalization.
That leaves a decision for whoever organizes the agents. When a test
exposes a limitation, should the next agent try another implementation,
challenge the test or question the contract?

[Contents](README.md) · [Next — Designing the optimizer](04-evolution.md)
