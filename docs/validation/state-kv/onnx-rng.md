# Can an optimizer merge two random draws?

Consider a denoiser that needs one random scalar for a step and four more
values for a perturbation. Combining the draws into one tensor of five
changes four results in the Mobius Philox profile. Counting output elements
or comparing only the final state misses this difference.

## A counterexample in six words of state

Start with a zero UINT32[6] input. The first two words encode the low and
high halves of the block index. The remaining pairs identify stream and key.
A block has four lanes. One draw discards the unused lanes of its last block.

```text
block 0          A0   A1   A2   A3
block 1          B0   B1   B2   B3

draw(5)          A0   A1   A2   A3   B0    next block 2
draw(1), draw(4) A0   B0   B1   B2   B3    next block 2
```

For raw words the second output changes from 0xe169c58d to 0xf8e4cca4.
The same distinction applies to uniforms and normals. A normal uses pairs
of lanes even when the caller only asks for the cosine member. For five
normals, lane B1 still determines the angle used to compute B0's sample.

## Which part needs a standard?

- Feedback pairs the six successor words with the next input. A caller can
  override that default to replay a step, or choose independent stream
  labels before scheduling samples together.
- The mathematical profile determines which words to consume. A fused
  implementation can evaluate independent counters in parallel if it
  preserves the logical draw boundaries. An implementation retaining
  unused lanes would need a different state contract.
- A checkpoint must publish the accepted latent and RNG together. The
  application decides when to publish. Skipping a draw entirely and
  discarding an executed draw's samples differ when the successor is live.

For these shapes, standard ONNX 29 already expresses the computation with
integer arithmetic, Range and tensor transforms. This example supports
specifying algorithms, lane order, consumption and rounding separately
from feedback. It supplies no evidence that a new opaque RNG type is
necessary. A graph with only a seed and no visible successor does not
supply the same replay contract.

## Reproduce

Run the [Native vector generator](onnx-feedback.md#reproduce-and-inspect-the-vectors)
and the [independent CPU replay](onnx-feedback.md#independent-cpu-replay-at-opset-28).
In `test_philox_tensor`, compare dataset 1 against datasets 3 and 4 in
sequence. The latter starts at block 1. Dataset 2 contains an empty draw.
The [oracle](../../../scripts/verify_state_rng.py) starts from known raw
words and computes transforms in NumPy independently of the graph.
Raw words, uniform values and state must agree exactly. Normal samples
use 2e-6 absolute and relative tolerances. All six datasets pass ONNX
1.24.0 ReferenceEvaluator, Native CPU at opset 29 and ORT 1.32.0 CPU
after version conversion to opset 28.
