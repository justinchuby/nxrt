#if DEBUG
import NXRT
@testable import Playground
import XCTest

final class TensorEditorTests: XCTestCase {
  func testMixedFeeds() async throws {
    let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "typed", withExtension: "onnx.textproto"))
    let source = try await Session.inspect(url).signature
    XCTAssertEqual(editorSymbols(source), [-1, -2, -3])
    let session = try await Session.load(url)
    let plan = try await session.signature()
    let sizes: [Int64: String] = [-1: "1", -2: "2", -3: "3"]
    let edits = ["ids": "9007199254740993, -2", "mask": "true, 0", "lengths": "2",
                 "image": "255, 1, 2, 3, 4, 5", "delta": "-128", "gain": "1.25"]
    let inputs = try feeds(source, plan, edits, sizes)
    XCTAssertEqual(inputs["ids"]?.shape, [1, 2])
    XCTAssertEqual(inputs["mask"]?.shape, [1, 2])
    XCTAssertEqual(inputs["image"]?.shape, [3, 2])
    XCTAssertEqual(inputs["gain"]?.shape, [])
    let outputs = try await session.run(inputs, outputs: plan.outputs.map(\.name))
    await session.close()
    for (name, input) in inputs {
      let output = try XCTUnwrap(outputs["out_" + name])
      XCTAssertEqual(output.bytes, input.bytes)
      XCTAssertEqual(output.dataType, input.dataType)
      let type = try XCTUnwrap(EditorType(rawValue: output.dataType))
      XCTAssertEqual(type.preview(output.bytes), name == "mask" ? "true, false" : try XCTUnwrap(edits[name]))
    }
    for (name, bad) in ["ids": "1", "mask": "1, 2", "lengths": "2147483648",
                        "image": "-1, 0, 1, 2, 3, 4", "delta": "128", "gain": "nan"] {
      XCTAssertThrowsError(try feeds(source, plan, [name: bad], sizes))
    }
    XCTAssertThrowsError(try feeds(source, plan, [:], [-1: "1000000"]))
    XCTAssertThrowsError(try feeds(source, plan, [:], [-2: "-1"]))
    XCTAssertEqual(try feeds(source, plan, [:], [-2: "0"])["ids"]?.bytes.count, 0)
  }
}
#endif
