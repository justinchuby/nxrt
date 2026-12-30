import Foundation
import NXRT
@testable import PlaygroundKit
import Testing

@Test func declaredFeedbackUsesLogicalNames() throws {
  let call = Catalog.nanoDecoder
  let initial = try call.initialState()
  #expect(initial.count == 16)
  #expect(initial["cache0"]?.shape == [1, 4, 0, 128])
  #expect(initial["cache2"]?.shape == [1, 8, 0, 128])
  #expect(call.inputPorts["cache2"] == "past_key_values.0.encoder.key")
  #expect(call.outputPorts["cache2"] == "present.0.encoder.key")
  #expect(try Catalog.starlingEncoder.initialState().count == 116)
  #expect(try Catalog.tiny.initialState()["cache0"]?.shape == [1, 16, 0, 4])
}

@Test func declaredDimensionsMustAgree() throws {
  let binding = Binding("pixels", "input", 1, [1, -1, -1])
  var symbols: [Int64: Int64] = [:]
  _ = try binding.checked(Tensor([0, 0, 0, 0], shape: [1, 2, 2]), &symbols)
  #expect(throws: (any Error).self) {
    try binding.checked(Tensor([0, 0], shape: [1, 2, 1]), &symbols)
  }
  #expect(throws: (any Error).self) { try binding.checked(nil, &symbols) }
}

// Optional host qualification against the pinned files, never a network test.
@Test(.enabled(if: ProcessInfo.processInfo.environment["NXRT_CATALOG_ROOT"] != nil))
func runCatalogStages() async throws {
  let path = try #require(ProcessInfo.processInfo.environment["NXRT_CATALOG_ROOT"])
  let root = URL(fileURLWithPath: path)
  func run(_ name: String, _ call: CatalogCall, _ inputs: [String: Tensor]) async throws -> [String: Tensor] {
    let url = root.appendingPathComponent(name).appendingPathComponent(call.artifact)
    let session = try await Session.load(url)
    do {
      let result = try await call.run(session, inputs)
      await session.close()
      return result
    } catch {
      await session.close()
      throw error
    }
  }
  func zeros(_ shape: [Int64]) -> Tensor {
    Tensor([Float](repeating: 0, count: Int(shape.reduce(1, *))), shape: shape)
  }
  let rgb = Tensor(dataType: 2, shape: [1, 224, 224, 3], bytes: Data(count: 224 * 224 * 3))
  let image = try await run("normalize", Catalog.normalize, ["rgb": rgb])
  _ = try await run("mobilenet", Catalog.mobilenet, image)
  _ = try await run("mnist", Catalog.mnist, ["image": zeros([1, 1, 28, 28])])
  _ = try await run("u2netp", Catalog.u2netp, ["image": zeros([1, 3, 320, 320])])
  _ = try await run("kolam", Catalog.kolam, ["noise": zeros([1, 100])])
  let ids = try Tensor(int64: [1, 2, 3], shape: [1, 3])
  var text = try ["input_ids": ids, "attention_mask": Tensor(int64: [1, 1, 1], shape: [1, 3])]
  _ = try await run("mms", Catalog.mms, text)
  text["token_type_ids"] = try Tensor(int64: [0, 0, 1], shape: [1, 3])
  _ = try await run("mnli", Catalog.mnli, text)
  text["token_type_ids"] = nil
  text["position_ids"] = try Tensor(int64: [0, 1, 2], shape: [1, 3])
  let past = try await run("tiny", Catalog.tiny, text.merging(Catalog.tiny.initialState()) { a, _ in a })
  text["attention_mask"] = try Tensor(int64: Array(repeating: 1, count: 6), shape: [1, 6])
  text["position_ids"] = try Tensor(int64: [3, 4, 5], shape: [1, 3])
  for key in Catalog.tiny.carries { text[key] = past[key] }
  _ = try await run("tiny", Catalog.tiny, text)
  let pcm = ["pcm": zeros([1, 16000])]
  let audio = try await run("nemoFeatures", Catalog.nemoFeatures, pcm)
  _ = try await run("nemo", Catalog.nemo, audio)
  let block = try await run("starlingFeatures", Catalog.starlingFeatures, ["pcm": zeros([7440])])
  var state = try Catalog.starlingEncoder.initialState()
  for _ in 0..<2 {
    state["x"] = block["x"]
    state = try await run("starlingEncoder", Catalog.starlingEncoder, state)
    state["encoder_out"] = nil
  }
  var prediction = try await run("starlingDecoder", Catalog.starlingDecoder,
                                 ["y": Tensor(int64: [-1, 0], shape: [1, 2])])
  prediction["encoder_out"] = zeros([1, 512])
  _ = try await run("starlingJoiner", Catalog.starlingJoiner, prediction)
  let features = try await run("nanoFeatures", Catalog.nanoFeatures, pcm)
  let encoded = try await run("nanoEncoder", Catalog.nanoEncoder, features)
  var decoder = try Catalog.nanoDecoder.initialState()
  decoder["encoder_hidden_states"] = encoded["last_hidden_state"]
  decoder["input_ids"] = ids
  for _ in 0..<2 {
    let result = try await run("nanoDecoder", Catalog.nanoDecoder, decoder)
    for key in Catalog.nanoDecoder.carries { decoder[key] = result[key] }
    decoder["input_ids"] = try Tensor(int64: [1], shape: [1, 1])
  }
}
