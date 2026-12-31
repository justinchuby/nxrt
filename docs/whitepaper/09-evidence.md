# 9 · What would convince us?

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-30T22:46:08-08:00`

NXRT faces two separate tests. Can it run a workload well? Does the proposed
development method help people and agents improve it? A fast runtime can
answer the first question while leaving the second open.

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

We propose a controlled comparison. Select tasks in several independent
areas, including a numerical kernel, a state transition and a memory policy.
Start from the same revisions. Give both groups the same safety obligations,
hardware, agent versions, time and review budgets.

- In one condition, supply the ordinary repository and a task description.
- In the other, also supply explicit local contracts, independent evaluation
  criteria and a process for escalating boundary changes.
- Repeat with independent runs and balanced task assignment. Keep the final
  workloads and failure cases hidden from both groups. Have reviewers assess
  changes without knowing the condition where practical.
- Count accepted improvements per total engineering cost, including contract
  authoring, rejected experiments, integration and subsequent repairs. Report
  regressions, review effort, cross-module edits and held-out performance
  separately. Repeat after combining independently accepted changes.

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
