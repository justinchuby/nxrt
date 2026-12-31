# Model import, packaging and workflows

## Build or load a model

| Starting point | Guide |
| --- | --- |
| Checkpoint with GGUF weights | [Bare GGUF import](BARE_GGUF_IMPORT.md) and [supported architectures](MOBIUS_ARCHITECTURE_COVERAGE.md) |
| A new architecture or importer | [Mobius modeling](../architecture/MOBIUS_MODELING.md) and [assembly boundaries](../architecture/decisions/authoring.md) |
| A directory or archive | [Model package](MODEL_PACKAGE.md) and [canonical decoder package](CANONICAL_SINGLE_DECODER_PACKAGE.md) |
| LoRA weights | [GGUF](adapters/GGUF_LORA.md), [PEFT](adapters/PEFT_LORA.md), [automatic targets](adapters/AUTOMATIC_LORA_TARGETS.md) and [serving](../server/LORA_SERVING.md) |
| Diffusion pipeline | [Diffusion](DIFFUSION.md) and [ComfyUI import](COMFYUI_IMPORT.md) |

## Define the workflow

Read the [workflow design](../architecture/INFERENCE_METADATA.md) for the rationale
and the [v2 authoring guide](AUTHORING_GUIDE.md) for examples. Use the
[metadata specification](../../specs/INFERENCE_METADATA_V2.md) to resolve
contract questions and the [extension registry](METADATA_EXTENSION_REGISTRY.md)
for optional declarations.

- [Pipeline execution](PIPELINE.md) and [workflow policy components](WORKFLOW_POLICY_COMPONENTS.md)
  explain control flow and portable operations. See the [Mobius producer](MOBIUS_WORKFLOW_PRODUCER.md)
  for generation details.
- [Runtime-hosted token selection](HOSTED_TOKEN_POLICY.md),
  [probabilities](TOKEN_PROBABILITIES.md), [grammar compilation](GRAMMAR_COMPILER.md)
  and [literal decoding](LITERAL_DECODER.md) cover sampling and text output.
- [Audio preprocessing](AUDIO_PREPROCESSING.md) and [channel XML](CHANNEL_XML_REALTIME.md)
  define package behavior. For client requests use the [server guide](../server/README.md).
- [State](../state/README.md), [encoder batching](ENCODER_BATCHING.md) and
  [workflow performance checks](../testing/WORKFLOW_PERFORMANCE_CONFORMANCE.md)
  cover cross-call behavior and validation.
