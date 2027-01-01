# Optional inference contracts

[Core](../INFERENCE_METADATA.md) · [Version and admission rules](../inference/EXTENSIONS.md) · [Application interfaces](../inference/INTERFACES.md)

These are **v3 design targets**. Only implement the contracts a workload
needs. A core reader can run a typed forecast without understanding any of
these names. Each page identifies the owner of the behavior, the checks
required before use and examples to test. A contract page alone does not
ship a driver, grant access to assets or certify an implementation.

| Contract | Binding boundary | Why it exists |
| --- | --- | --- |
| [Tensor feedback](TENSOR_STATE_BINDING.md) | Checked tensor ABI | Preserve externally observable tensor encodings and recovery |
| [Text embeddings](TEXT_EMBEDDING.md) | Application driver | Reduce one token sequence to a vector with an explicit pooling policy |
| [Generation](GENERATION.md) | Application driver | Coordinate token selection, feedback and stopping |
| [Speculation](SPECULATIVE_DECODING.md) | Application driver | Select a consistent accepted prefix across resources |
| [Parameter adapters](ADAPTERS.md) | Host step | Apply explicitly selected weights |
| [Transcription](TRANSCRIPTION.md) | Application driver | Interpret frame lengths, feedback, clock and text |
| [Text assembly](TEXT_ASSEMBLY.md) | Application driver | Assemble text and bind token rows to a program |
| [Audio](AUDIO.md) | Application driver and output protocol | Distinguish PCM, encoding and playback |
| [Tools](TOOL_PROTOCOLS.md) | Application driver | Pair rendering and incremental parsing |
| [Catalogue capabilities](CATALOGUE.md) | Drivers, steps and hints | Image, text, segmentation, synthesis and reusable host steps |
| [Decisions](DECISION.md) | Application driver | Validate joint questions, structural inputs and calibrated heads |

Identities on existing v3 examples identify the proposed targets. The
tensor feedback page defines validation shared by contracts and introduces
no mandatory wire field. Tools and decisions describe the target mappings
from existing v2 behavior. Their [tool](examples/tools.yaml) and [decision](examples/decision.yaml)
fixtures describe v3 bindings. Native conformance remains an implementation
requirement. Preserve all declared semantics during cutover
or reject the unsupported capability explicitly.

A third-party provider supplies an owned identity and revision, a typed
decoder for its exact parameters, checks for the resolved signature and
effects, and an implementation at the advertised boundary. Reject unknown
fields unless the revision explicitly allows them. Keep native library
selection and permissions in trusted host configuration. Run the same
conformance cases through direct, managed and served paths that advertise
the capability.
