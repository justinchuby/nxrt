import Foundation
import NXRT
import Testing

private let fixture = URL(fileURLWithPath: #filePath)
  .deletingLastPathComponent()
  .appendingPathComponent("../../../native/relu.onnx.textproto")
  .standardizedFileURL
private let input = Tensor([-1, 0, 2, 3], shape: [1, 4])

@Test func runAndRelease() async throws {
  let session = try await Session.load(fixture)
  let outputs = try await session.run(["X": input], outputs: ["Y"])
  let second = try await session.run(["X": Tensor([4, -5, 6, -7], shape: [1, 4])], outputs: ["Y"])
  async let firstClose: Void = session.close()
  async let secondClose: Void = session.close()
  _ = await (firstClose, secondClose)
  let result = try #require(outputs["Y"])
  #expect(result.shape == [1, 4])
  #expect(try result.floats() == [0, 0, 2, 3])
  #expect(try second["Y"]?.floats() == [4, 0, 6, 0])
  await #expect(throws: NXRTError.self) {
    try await session.run(["X": input], outputs: ["Y"])
  }
}

@Test func nativeErrorsRemainActionable() async throws {
  let session = try await Session.load(fixture)
  do {
    _ = try await session.run(["X": input], outputs: ["missing"])
    Issue.record("Invalid output accepted")
  } catch let error as NXRTError {
    #expect(error.code == 2)
    #expect(error.message.contains("missing"))
  }
  await #expect(throws: NXRTError.self) {
    try await session.run(["X": Tensor([1], shape: [1, 4])], outputs: ["Y"])
  }
  await #expect(throws: NXRTError.self) {
    try await session.run(["X\0suffix": input], outputs: ["Y"])
  }
  await #expect(throws: NXRTError.self) {
    try await session.run(["X": input], outputs: ["Y", "Y"])
  }
  let outputs = try await session.run(["X": input], outputs: ["Y"])
  #expect(try outputs["Y"]?.floats() == [0, 0, 2, 3])
  await session.close()
}

@Test func loadFailure() async {
  await #expect(throws: NXRTError.self) {
    try await Session.load(fixture.appendingPathExtension("missing"))
  }
}
