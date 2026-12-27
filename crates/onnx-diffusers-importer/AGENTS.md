# onnx-diffusers-importer

Follow [RULES.md](../../RULES.md).

## Owns

Interpret local Diffusers directories, resolve component classes and tensor roles,
validate cross-component contracts and assemble portable workflows.

## Does not own

Network access, Python execution, SafeTensors range parsing, model graph
primitives, session execution and provider policy.

## Dependency boundary

Use the loader for original weight admission, the Transformers frontend for
text checkpoints, Mobius for graphs and metadata for workflow contracts.
Engine and EPs stay outside production dependencies.
