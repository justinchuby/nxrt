# Stateful inference

Start with the [streaming sum](STATEFUL_INFERENCE.md#run-a-streaming-sum)
to see a caller pass a result from one invocation into the next.

| Question | Guide |
| --- | --- |
| How do I supply state, choose a session, fork or reset? | [Stateful inference](STATEFUL_INFERENCE.md) |
| How do I persist and validate a native session? | [Native session state files](NATIVE_SESSION_STATE.md) |
| How do I checkpoint a packaged workflow? | [Workflow checkpoints](../genai/WORKFLOW_CHECKPOINTS.md) |
| How do I resume a named conversation in a service? | [Rust serving](../server/RUST_SERVING.md#open-and-resume-a-named-session) |
| Which values does an operator consume and produce? | [Functional state operators](../architecture/STATE_OPERATORS.md) |
| Who can publish a new version or recover from failure? | [Ownership and recovery](../architecture/decisions/state.md) |

A graph describes logical state. A session file persists a supported
representation. Verify the reader's compatibility and recovery guarantees
before treating a saved file as a portable checkpoint.
