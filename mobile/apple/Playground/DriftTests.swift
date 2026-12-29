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

  func testMultiRowAttention() async throws {
    let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "attention", withExtension: "onnx.textproto"))
    let cpu = try await Session.load(url, placement: .require(.cpu))
    let reference = try await run(cpu)
    await cpu.close()
    XCTAssertEqual(try reference[0]["y"]?.floats().first, 1.25)

    #if TEST_DRIFT_METAL
    let metal = try await Session.load(url, placement: .requireDriftMetal)
    let evidence = try await metal.preparationReport()
    XCTAssertEqual(evidence.requestedPlacement, .requireDriftMetal)
    XCTAssertEqual(Set(evidence.unresolvedInputs.map(\.name)), ["pk", "pv"])
    let plan = evidence.placement
    XCTAssertNil(plan.fallbackReason)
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
