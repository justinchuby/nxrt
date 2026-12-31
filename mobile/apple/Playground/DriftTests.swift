import NXRT
import XCTest

/// Hosted by Playground so the provider resolves from the real app bundle.
final class DriftTests: XCTestCase {
  private func run(_ session: Session) async throws -> [[String: Tensor]] {
    let q = Tensor([0, 0.5, 1, -1, 1, 0.5, 0.25, -0.5], shape: [1, 2, 4])
    let k = Tensor([1, 2, 3, 4], shape: [1, 2, 2])
    let v = Tensor([2, 4, 8, 16], shape: [1, 2, 2])
    var key = Tensor(Array(repeating: 1, count: 6), shape: [1, 2, 3, 1])
    var value = key
    var rounds: [[String: Tensor]] = []
    for length: Int64 in [5, 7, 9] {
      let result = try await session.run(
        ["q": q, "k": k, "v": v, "pk": key, "pv": value], outputs: ["y", "key", "value"])
      key = try XCTUnwrap(result["key"])
      value = try XCTUnwrap(result["value"])
      XCTAssertEqual(key.shape, [1, 2, length, 1])
      XCTAssertEqual(value.shape, key.shape)
      rounds.append(result)
    }
    return rounds
  }

  // Exercise the same native grant transition as a memory warning. Require
  // observed overlap rather than assuming the worker has started after a delay.
  func testInFlightPressure() async throws {
    let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "attention", withExtension: "onnx.textproto"))
    let rows = 262144
    let past: [Int64] = [1, 2, Int64(rows), 1]
    let feeds = [
      "q": Tensor(Array(repeating: 0, count: 8), shape: [1, 2, 4]),
      "k": Tensor([1, 2, 3, 4], shape: [1, 2, 2]),
      "v": Tensor([5, 6, 7, 8], shape: [1, 2, 2]),
      "pk": Tensor(Array(repeating: 0, count: rows * 2), shape: past),
      "pv": Tensor(Array(repeating: 1, count: rows * 2), shape: past),
    ]
    let outputs = ["y", "key", "value"]
    for cancel in [false, true] {
      let host = try ConcurrencyLimiter(limit: 1)
      let session = try await Session.load(url, diagnostics: true, placement: .require(.cpu), admission: host)
      let call = Task.detached { try await session.run(feeds, outputs: outputs) }
      let deadline = ContinuousClock.now + .seconds(5)
      while try host.snapshot().active == 0 && ContinuousClock.now < deadline { await Task.yield() }
      try host.setLimit(0)
      if cancel { call.cancel() }
      let during = try host.snapshot()
      XCTAssertEqual(during.limit, 0)
      XCTAssertEqual(during.active, 1, "Pressure must overlap the admitted run")
      let result = await call.result
      XCTAssertEqual(try host.snapshot().active, 0)
      do {
        _ = try await session.run(feeds, outputs: outputs)
        XCTFail("Retired session accepted another call")
      } catch let error as NXRTError {
        XCTAssertTrue(error.message.contains("admission denied"), error.message)
      }
      let stats = try await session.diagnostics()
      XCTAssertEqual(stats.successfulRuns, 1)
      await session.close()
      if cancel {
        XCTAssertThrowsError(try result.get()) { XCTAssertTrue($0 is CancellationError) }
      } else {
        let tensors = try result.get()
        let key = try XCTUnwrap(tensors["key"])
        let value = try XCTUnwrap(tensors["value"])
        XCTAssertEqual(key.shape, [1, 2, Int64(rows + 2), 1])
        XCTAssertEqual(value.shape, key.shape)
        let zeros = Array(repeating: Float(0), count: rows)
        let ones = Array(repeating: Float(1), count: rows)
        XCTAssertTrue(try key.floats() == zeros + [1, 3] + zeros + [2, 4])
        XCTAssertTrue(try value.floats() == ones + [5, 7] + ones + [6, 8])
      }
    }
  }

  func testMultiRowAttention() async throws {
    let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "attention", withExtension: "onnx.textproto"))
    let cpu = try await Session.load(url, placement: .require(.cpu))
    let reference = try await run(cpu)
    await cpu.close()
    XCTAssertEqual(try reference[0]["y"]?.floats().first, 1.25)

    #if TEST_DRIFT_METAL
    #if NXRT_TRACE_DRIFT
    // The plugin reads this once. Run this test alone in a fresh test host.
    XCTAssertEqual(setenv("NXRT_DRIFT_METAL_TIMING", "1", 1), 0)
    #endif
    let metal = try await Session.load(url, placement: .requireDriftMetal)
    let evidence = try await metal.preparationReport()
    XCTAssertEqual(evidence.requestedPlacement, .requireDriftMetal)
    XCTAssertEqual(Set(evidence.unresolvedInputs.map(\.name)), ["pk", "pv"])
    let plan = evidence.placement
    XCTAssertNil(plan.fallbackReason)
    XCTAssertEqual(plan.regions ?? 1, 1)
    let region = try await metal.executionRegion(at: 0)
    XCTAssertEqual(region.provider, "ml_drift")
    let results = try await run(metal)
    await metal.close()
    for (step, outputs) in results.enumerated() {
      for name in ["y", "key", "value"] {
        let actual = try XCTUnwrap(outputs[name])
        let expected = try XCTUnwrap(reference[step][name])
        XCTAssertEqual(actual.shape, expected.shape)
        let a = try actual.floats()
        let b = try expected.floats()
        XCTAssertEqual(a.count, b.count)
        for (x, y) in zip(a, b) {
          XCTAssertEqual(x, y, accuracy: 1e-5, "\(name) at step \(step)")
        }
      }
    }
    #if NXRT_TRACE_DRIFT
    print("nxrtAttentionVerified=metal")
    #endif
    #else
    do {
      let unexpected = try await Session.load(url, placement: .requireDriftMetal)
      await unexpected.close()
      XCTFail("Exclusive Metal succeeded without its plugin")
    } catch let error as NXRTError {
      XCTAssertTrue(error.message.contains("NXRTDrift.framework"), error.message)
    }
    #endif
  }
}
