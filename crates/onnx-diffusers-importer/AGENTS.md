# onnx-diffusers-importer

Follow [RULES.md](../../RULES.md).

## Owns

Interpret local Diffusers directories, resolve component classes and tensor roles,
validate cross-component contracts and assemble portable workflows.
For [v3 authoring](../../specs/inference/AUTHORING.md), compose peer programs
over shared components. Preserve solver order, random draws, controls and
output choices. Delegate publication and execution to their respective owners.

## Does not own

Network access, Python execution, SafeTensors range parsing, model graph
primitives, session execution and provider policy.

## Dependency boundary

Use the loader for original weight admission, the Transformers frontend for
text checkpoints, Mobius for graphs and metadata for workflow contracts.
Engine and EPs stay outside production dependencies.

## Authored graph checks

Use `checked_package` in workflow tests, including tests that edit the package
before export. It checks every component under its registry name before
serialization. For standalone transformer and video decoder exports, derive the V3 program
from final graph ports with Mobius `direct_program`. For a standalone component, call `quality::assert_clean` on its
graph before execution. Keep numerical, layout and checkpoint rejection tests.

If a fixed configuration removes a branch, bind and validate the original
parameters first. Account for exact omitted keys with `finish_omitting` and
exercise a configuration where the branch is live.
