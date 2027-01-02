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
  let metadata = workflowDocuments.appendingPathComponent("../../native/tests/workflow/inference_metadata.json").standardizedFileURL
  try FileManager.default.copyItem(at: metadata, to: root.appendingPathComponent("inference_metadata.json"))
  let model = try await Workflow.load(root)
  let input = Tensor([-1, 2, 0, 3], shape: [1, 4])
  await #expect(throws: (any Error).self) { try await model.run(["X": input], outputs: ["scores"]) }
  await #expect(throws: (any Error).self) { try await model.run(["pixels": input], outputs: ["Y"]) }
  let outputs = try await model.run(["pixels": input], outputs: ["scores"])
  #expect(try outputs["scores"]?.floats() == [0, 2, 0, 3])
  await model.close()
  await #expect(throws: (any Error).self) { try await model.reset() }
}

@Test(arguments: ["classifier.json", "workflow/inference_metadata.json"])
func inspectPrepareAndRun(metadata: String) async throws {
  let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
  defer { try? FileManager.default.removeItem(at: root) }
  let native = workflowDocuments.appendingPathComponent("../../native").standardizedFileURL
  try FileManager.default.copyItem(at: native.appendingPathComponent("relu.onnx.textproto"),
                                   to: root.appendingPathComponent("model.onnx.textproto"))
  try FileManager.default.copyItem(at: native.appendingPathComponent("tests/\(metadata)"),
                                   to: root.appendingPathComponent("inference_metadata.json"))
  let input = Tensor([-1, 2, 0, 3], shape: [1, 4])
  let package = try await Model.inspect(root)
  let entry = try #require(package.descriptors.first { $0.contract == "nxrt.tensor" })
  #expect(entry.entry == (metadata == "classifier.json" ? "main" : nil))
  #expect(entry.version == 1)
  let ports = try #require(entry.tensors)
  #expect(Array(ports.inputs.keys) == ["pixels"])
  #expect(Array(ports.outputs.keys) == ["scores"])
  #expect(entry.availability.status == "needs_preparation")
  let prepared = try await package.prepareTensors()
  await #expect(throws: (any Error).self) { try await package.prepareTensors() }
  await #expect(throws: (any Error).self) { try await prepared.run(["X": input], outputs: ["scores"]) }
  await #expect(throws: (any Error).self) { try await prepared.run(["pixels": input], outputs: ["Y"]) }
  for _ in 0..<2 {
    let values = try await prepared.run(["pixels": input], outputs: ["scores"])
    #expect(try values["scores"]?.floats() == [0, 2, 0, 3])
  }
  await prepared.close()
  await package.close()
  await #expect(throws: (any Error).self) { try await prepared.run(["pixels": input], outputs: ["scores"]) }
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
                                externalData: files.first { $0.lastPathComponent.hasSuffix("_data") || ["vocab.json", "pair.json"].contains($0.lastPathComponent) }.map { ($0, $0.lastPathComponent) },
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
  _ = try await run("mms", ["waveform"], text)
  text["token_type_ids"] = try Tensor(int64: [0, 0, 1], shape: [1, 3])
  _ = try await run("mnli", ["logits"], text)
  text["token_type_ids"] = nil
  text["position_ids"] = try Tensor(int64: [0, 1, 2], shape: [1, 3])
  let folder = root.appendingPathComponent("tiny")
  let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
  let graph = try #require(files.first { $0.pathExtension == "onnx" })
  for index in 0..<16 { text["cache\(index)"] = zeros([1, 16, 0, 4]) }
  let inputs = text
  try await Stage.withModel("tiny", graph, metadataRoot: workflowDocuments,
                            sidecar: (folder.appendingPathComponent("text.json"), "text.json")) { model in
    let view = try #require(model.descriptors.first { $0.contract == "nxrt.tensor" }?.generation["generate"])
    #expect(view.stopIDs == [50256])
    #expect(view.vocabSize == 50257)
    let prepared = try await model.prepareTensors()
    func logits() async throws -> Data {
      let outputs = try await prepared.run(inputs, outputs: ["logits"])
      return try #require(outputs["logits"]).bytes
    }
    func generate() async throws -> [UInt32] {
      try await prepared.withTokens("Once upon a time", interface: "generate",
                                    maxPromptTokens: 4, maxNewTokens: 3) { events in
        var tokens = [UInt32]()
        for try await event in events {
          #expect(event.consumed == tokens.count + 4)
          #expect(event.feedbackBytes == event.consumed * 4096)
          tokens.append(event.token)
        }
        #expect(tokens.count == 3)
        return tokens
      }
    }
    let first = try await logits()
    let tokens = try await generate()
    #expect(try await generate() == tokens)
    #expect(try await logits() == first)
  }
  let pcm = ["pcm": zeros([1, 16000])]
  let audio = try await run("nemoFeatures", ["audio_signal", "length"], pcm)
  _ = try await run("nemo", ["logprobs"], audio)
  let block = try await run("starlingFeatures", ["x"], ["pcm": zeros([7440])])
  let encoder = try await open("starlingEncoder", execution: .feedback)
  for expected in [Int64(16), 32] {
    let result = try await encoder.run(block, outputs: ["encoder_out", "cache115"])
    let count = try result["cache115"]?.int64s()
    #expect(count == [expected])
  }
  await encoder.close()
  var prediction = try await run("starlingDecoder", ["decoder_out"],
                                 ["y": Tensor(int64: [-1, 0], shape: [1, 2])])
  prediction["encoder_out"] = zeros([1, 512])
  _ = try await run("starlingJoiner", ["logit"], prediction)
  let features = try await run("nanoFeatures", ["input_features"], pcm)
  let encoded = try await run("nanoEncoder", ["last_hidden_state", "word_timestamp_logits", "word_boundary_logits"], features)
  for _ in 0..<2 {
    let nano = try await open("nanoDecoder", execution: .feedback)
    var decoder: [String: Tensor] = [:]
    decoder["encoder_hidden_states"] = encoded["last_hidden_state"]
    decoder["input_ids"] = ids
    for expected in [Int64(3), 4] {
      let result = try await nano.run(decoder, outputs: ["logits", "cache0"])
      #expect(result["cache0"]?.shape[2] == expected)
      decoder["input_ids"] = try Tensor(int64: [1], shape: [1, 1])
    }
    await nano.close()
  }
}
#endif
