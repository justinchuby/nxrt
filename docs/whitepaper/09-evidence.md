# 9 · What would convince us?

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-31T08:01:32-08:00`

NXRT faces two separate tests. Can it run a workload well? Does the proposed
development method help people and agents improve it? A fast runtime can
answer the first question while leaving the second open.

## Could we ship a new workflow to an unchanged runtime?

**Proposed portability test.** Freeze the runtime, task drivers and
provider set. Give a separate author the [workflow contract](05-portability.md#who-writes-the-inference-loop).
Ask for a previously unseen composition of supported operations, with
an independent reference for the expected outputs and state transitions.

Load the package offline through public interfaces. Discover its entry,
execute it and compare intermediate decisions, published results and final
state with the reference. Rename the package and repeat. Then change
one declared dependency in a way that changes the expected result.
For example, swap the positive and negative inputs to guidance in a
fixture with distinct predictions. Renaming catches a name-based dispatch.
Rewiring catches a hardcoded loop that survives the rename.

Finally, require an unsupported effect. The host should explain the
missing requirement before making any effect visible. Record every
model-specific code change needed to pass. A new family switch for an
already expressible workflow is evidence against the design. A genuinely
new primitive identifies the present limit of the contract.

## A speedup with the wrong explanation

After commit `607dba714` moved intermediate shapes and strides inline,
the CPU dispatch study reported a drop at graph depth 100 from 2,518.4 to
2,309.2 instructions per node. The initial explanation said a stride calculation had
disappeared. A later check found that its own instruction count had risen
from 51.5 to 75.2 per node.

The investigator had searched the thirty most expensive source lines.
Work spread across many lines could vanish from that ranking even as its
total cost grew. A breakdown by symbol exposed the error and showed savings
in allocation-related work.

A correct acceptance decision can leave behind a false lesson. The next
agent may optimize the wrong thing. Record the observed result separately
from the proposed mechanism, and choose a measurement capable of disproving
the mechanism. Instruction counts alone do not establish elapsed time.

## A local optimization exposes a second lifetime

On build `4cd8f83f1`, a contributor compared 64 and 256 generated tokens
from the same 512-token prompt to estimate marginal driver calls per token. On Windows 11 ARM64 under WDDM, serving
Qwen2.5-3B-Instruct Q4_K_M, a 1 GiB physical-handle pool brought the reported
create and release counts from about 42 each to zero. Mapping and unmapping
still occurred about 43 times each per token.

The result separates physical backing from address mappings. It motivates
[a follow-up design](../architecture/decisions/execution.md#cuda-change-storage-at-the-right-timescale) for
retaining mapped workspace. It cannot tell us how much time that change
will save or whether the same policy helps on Linux. A useful next trial
holds kernel selection and scratch placement constant, varies mapping
retention, and measures both latency and recovery under pressure.

The original [CPU correction](https://github.com/justinchuby/nxrt/issues/1077#issuecomment-5421007812)
and [CUDA measurements](https://github.com/justinchuby/nxrt/issues/5787)
provide the experiment records. These observations belong to those builds.

## Test the development method directly

**Proposed experiment.** Neither investigation above compares development
methods. To test the claim in [chapter 4](04-evolution.md#what-should-we-reward-an-agent-system-for),
ask which team delivers the better integrated program at the same total
budget. A team cannot improve its score by splitting a change into more
patches.

Pair trials by task and starting revision. Include a numerical kernel,
a state transition and a memory policy. Give both teams the same hardware,
agent versions, safety obligations and budget for development and review.
Randomize assignment within pairs. One team receives the ordinary repository
and task description. The other also receives explicit local contracts,
independent acceptance criteria and a process for escalating boundary
changes. Both face the same final tests. Keep those cases hidden.

**Decide how to score the programs before the trial.** Fix the product
objective, workload weights and follow-up window. Charge for writing the
extra contracts, failed attempts, integration, review and repairs against
the same budget. Compare the combined changes with the starting revision. A hard violation
disqualifies the candidate. If no feasible replacement ships, keep the
baseline and record zero improvement. A feasible replacement that raises cost scores below zero. Report violations and failed deliveries even when the baseline survives.

For example, suppose lower cost is better and both teams start at 100.
One team lands ten changes and finishes at 96. The other deletes a cache
and finishes at 90. The improvements are 4 and 10. The paired advantage
of the second team is 6, regardless of how many changes were accepted.

Repeat independently. Report paired differences and uncertainty by task,
with [same-distribution and shifted results](03-evaluation.md#did-we-learn-the-benchmark-or-did-the-world-change)
separate. Where possible, blind reviewers to the condition. Record review
effort, cross-module edits and patch counts to explain the outcome.

Then give a fresh agent a related task on a different device. Let it
inherit the first round's repository and decision records, with no access
to the original agents. Measure time to a reproducible baseline, whether
it repeats a disproved hypothesis and how much of the earlier evaluation
still applies. This tests whether the process accumulates useful knowledge
across generations of agents.

If the second condition only wins on visible benchmarks, loses its gains
after integration, or costs more to keep current than it saves, the thesis
needs revision. If it helps, vary one part of the method at a time to learn
which part earned its cost.

## What if code generation becomes almost free?

A fixed appliance may need only a verified native function. A browser still
has to arbitrate resources when two tabs and a voice call compete. The
[longer thought experiment](../architecture/decisions/future.md) suggests
a test for the architecture. Can a known deployment eliminate a decision
that a shared host must keep open, while both preserve the same result?

Return to the three proposals from the opening chapter. Test the new kernel
on unseen shapes. Check cache ownership across users. Measure the work moved
to startup over the lifetime of a real deployment. Then run the surviving
changes together. We want the next agent to inherit both a better program
and a better way to decide what belongs in it.

If an agent can rewrite a module in an afternoon, the most valuable thing
we wrote the night before may be the test that tells us when to throw the
rewrite away.

**Specify the invariants. Make the contracts explicit. Leave the implementation open.**

[Contents](README.md) · [Return to the thesis](01-search.md)
