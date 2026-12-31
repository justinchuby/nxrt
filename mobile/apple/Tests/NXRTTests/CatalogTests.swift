import Foundation
import NXRT
@testable import PlaygroundKit
import Testing

#if NXRT_WORKFLOW
import NXRTWorkflow

let workflowDocuments = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
  .appendingPathComponent("../../../catalog/workflows")

@Test func workflowUsesLogicalNames() async throws {
  let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
  defer { try? FileManager.default.removeItem(at: root) }
  let graph = workflowDocuments.appendingPathComponent("../../native/relu.onnx.textproto").standardizedFileURL
  try FileManager.default.copyItem(at: graph, to: root.appendingPathComponent("model.onnx.textproto"))
  let document = """
    {"schema_version":"v2","pipeline":{"workflow":{
      "publication_mode":"commit_only",
      "inputs":{"signal":{"source":{"kind":"application","name":"pixels"},"role":{"kind":"opaque"},
        "contract":{"dtype":"float32","shape":[1,4]}}},
      "outputs":{"scores":{"role":"tensor","stage":"pre_adapter","family":{"kind":"materialized"},
        "contract":{"dtype":"float32","shape":[1,4]}}},
      "components":{"activation":{"implementation":{"kind":"onnx","artifact":"model.onnx.textproto"}}},
      "steps":[{"kind":"invoke","component":"activation","inputs":{"X":"signal"},"outputs":{"Y":"result"}},
               {"kind":"emit","output":"scores","value":"result","mode":"replace"}]
    }}}
    """
  try Data(document.utf8).write(to: root.appendingPathComponent("inference_metadata.json"))
  let model = try await Workflow.load(root)
  let input = Tensor([-1, 2, 0, 3], shape: [1, 4])
  await #expect(throws: (any Error).self) { try await model.run(["X": input], outputs: ["scores"]) }
  await #expect(throws: (any Error).self) { try await model.run(["pixels": input], outputs: ["Y"]) }
  let outputs = try await model.run(["pixels": input], outputs: ["scores"])
  #expect(try outputs["scores"]?.floats() == [0, 2, 0, 3])
  let package = try await Model.inspect(root)
  let entry = try #require(package.descriptors.first)
  #expect(entry.entry == nil)
  #expect(entry.contract == "nxrt.tensor" && entry.version == 1)
  #expect(entry.availability.status == "needs_preparation")
  let prepared = try await package.prepareTensors()
  await #expect(throws: (any Error).self) { try await package.prepareTensors() }
  await #expect(throws: (any Error).self) { try await prepared.run(["X": input], outputs: ["scores"]) }
  for _ in 0..<2 {
    let values = try await prepared.run(["pixels": input], outputs: ["scores"])
    #expect(try values["scores"]?.floats() == [0, 2, 0, 3])
  }
  await prepared.close()
  await package.close()
  await #expect(throws: (any Error).self) { try await prepared.run(["pixels": input], outputs: ["scores"]) }
  await model.close()
  await #expect(throws: (any Error).self) { try await model.reset() }
}

// Optional host qualification against the pinned files, never a network test.
@Test(.enabled(if: ProcessInfo.processInfo.environment["NXRT_CATALOG_ROOT"] != nil))
func runCatalogStages() async throws {
  let path = try #require(ProcessInfo.processInfo.environment["NXRT_CATALOG_ROOT"])
  let root = URL(fileURLWithPath: path)
  func open(_ name: String, execution: Stage.Execution = .tensors) async throws -> Stage {
    let folder = root.appendingPathComponent(name)
    let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
    let graph = try #require(files.first { ["onnx", "textproto"].contains($0.pathExtension) })
    return try await Stage.load(name, graph, execution: execution,
                                externalData: files.first { $0.lastPathComponent.hasSuffix("_data") }.map { ($0, $0.lastPathComponent) },
                                metadataRoot: workflowDocuments)
  }
  func run(_ name: String, _ outputs: [String], _ inputs: [String: Tensor], execution: Stage.Execution = .tensors) async throws -> [String: Tensor] {
    let session = try await open(name, execution: execution)
    do {
      let result = try await session.run(inputs, outputs: outputs)
      await session.close()
      #expect(Set(result.keys) == Set(outputs))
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
  let image = try await run("normalize", ["input"], ["rgb": rgb])
  _ = try await run("mobilenet", ["output"], image)
  _ = try await run("mnist", ["scores"], ["image": zeros([1, 1, 28, 28])])
  _ = try await run("u2netp", ["mask"], ["canvas": Tensor(dataType: 2, shape: [1, 320, 320, 3], bytes: Data(count: 320 * 320 * 3))])
  _ = try await run("kolam", ["picture"], ["noise": zeros([1, 100])])
  let ids = try Tensor(int64: [1, 2, 3], shape: [1, 3])
  var text = try ["input_ids": ids, "attention_mask": Tensor(int64: [1, 1, 1], shape: [1, 3])]
  _ = try await run("mms", ["waveform"], text, execution: .privateNodes)
  text["token_type_ids"] = try Tensor(int64: [0, 0, 1], shape: [1, 3])
  _ = try await run("mnli", ["logits"], text)
  text["token_type_ids"] = nil
  text["position_ids"] = try Tensor(int64: [0, 1, 2], shape: [1, 3])
  let tiny = try await open("tiny", execution: .feedback)
  #expect(try await tiny.workflow.info(token: 50256).stop)
  #expect(try await tiny.workflow.info().vocabulary == 50257)
  let original = text
  let first = try await tiny.run(text, outputs: ["logits"])
  #expect(try await tiny.workflow.info().feedbackBytes == 3 * 4096)
  text["attention_mask"] = try Tensor(int64: Array(repeating: 1, count: 6), shape: [1, 6])
  text["position_ids"] = try Tensor(int64: [3, 4, 5], shape: [1, 3])
  _ = try await tiny.run(text, outputs: ["logits"])
  #expect(try await tiny.workflow.info().feedbackBytes == 6 * 4096)
  try await tiny.workflow.reset()
  #expect(try await tiny.workflow.info().feedbackBytes == 0)
  let replay = try await tiny.run(original, outputs: ["logits"])
  #expect(first["logits"]?.bytes == replay["logits"]?.bytes)
  await tiny.close()
  let pcm = ["pcm": zeros([1, 16000])]
  let audio = try await run("nemoFeatures", ["audio_signal", "length"], pcm)
  _ = try await run("nemo", ["logprobs"], audio)
  let block = try await run("starlingFeatures", ["x"], ["pcm": zeros([7440])])
  let encoder = try await open("starlingEncoder", execution: .feedback)
  for _ in 0..<2 {
    _ = try await encoder.run(block, outputs: ["encoder_out"])
  }
  await encoder.close()
  var prediction = try await run("starlingDecoder", ["decoder_out"],
                                 ["y": Tensor(int64: [-1, 0], shape: [1, 2])])
  prediction["encoder_out"] = zeros([1, 512])
  _ = try await run("starlingJoiner", ["logit"], prediction)
  let features = try await run("nanoFeatures", ["input_features"], pcm)
  let encoded = try await run("nanoEncoder", ["last_hidden_state", "word_timestamp_logits", "word_boundary_logits"], features)
  let nano = try await open("nanoDecoder", execution: .feedback)
  var decoder: [String: Tensor] = [:]
  decoder["encoder_hidden_states"] = encoded["last_hidden_state"]
  decoder["input_ids"] = ids
  for _ in 0..<2 {
    _ = try await nano.run(decoder, outputs: ["logits"])
    decoder["input_ids"] = try Tensor(int64: [1], shape: [1, 1])
  }
  await nano.close()
}
#endif
