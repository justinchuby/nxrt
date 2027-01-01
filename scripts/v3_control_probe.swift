// Opt-in hardware check for the V3 resident-program conformance fixture.
// One Metal submission owns the branch, all iterations and the final count.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let library = try device.makeLibrary(source: """
#include <metal_stdlib>
using namespace metal;
kernel void rollout(device float4 *value [[buffer(0)]],
                    device uint *control [[buffer(1)]]) {
    uint limit = control[0] ? control[1] : 0;
    if (limit > control[2]) {
        control[3] = 0xffffffffu;
        return;
    }
    float4 carry = value[0];
    for (uint i = 0; i < limit; ++i) {
        carry += 1.0f;
    }
    value[0] = carry;
    control[3] = limit;
}
""", options: nil)
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "rollout")!)
let args = Array(CommandLine.arguments.dropFirst())
precondition(args.count == 7)
var seed = args[3...].map { Float($0)! }
var parameters = args[0..<3].map { UInt32($0)! } + [0]
let x = device.makeBuffer(bytes: &seed, length: 16, options: .storageModeShared)!
let controls = device.makeBuffer(bytes: &parameters, length: 16, options: .storageModeShared)!
let queue = device.makeCommandQueue()!
let command = queue.makeCommandBuffer()!
let encoder = command.makeComputeCommandEncoder()!
encoder.setComputePipelineState(pipeline)
encoder.setBuffer(x, offset: 0, index: 0)
encoder.setBuffer(controls, offset: 0, index: 1)
let one = MTLSize(width: 1, height: 1, depth: 1)
encoder.dispatchThreads(one, threadsPerThreadgroup: one)
encoder.endEncoding()
command.commit()
command.waitUntilCompleted()
precondition(command.status == .completed)
let count = controls.contents().assumingMemoryBound(to: UInt32.self)[3]
let values = x.contents().assumingMemoryBound(to: Float.self)
print(count, values[0], values[1], values[2], values[3])
