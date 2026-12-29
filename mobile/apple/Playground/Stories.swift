import Foundation
import NXRT
import NXRTHub
import NXRTText
import SwiftUI

struct Stories: Sendable {
  let model: HubArtifact
  let tokenizer: HubArtifact

  static let pins: Stories? = {
    func pin(_ name: String) throws -> HubArtifact {
      guard let url = Bundle.main.url(forResource: name, withExtension: "json") else {
        throw LabError("Missing TinyStories descriptor.")
      }
      return try HubArtifact(descriptor: Data(contentsOf: url), maxBytes: 16_000_000)
    }
    return try? Stories(model: pin("tiny"), tokenizer: pin("tiny_tokenizer"))
  }()

  private func ids(_ values: [Int64]) -> Tensor {
    Tensor(dataType: 7, shape: [1, Int64(values.count)], bytes: values.withUnsafeBytes { Data($0) })
  }

  func generate(root: URL, admission: HostAdmission, prompt: String, update: @MainActor @Sendable (String) -> Void) async throws {
    guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, prompt.utf8.count <= 1024 else {
      throw LabError("Enter 1–1024 bytes of text.")
    }
    let path = try model.open(in: root)
    let codec = try Tokenizer(json: Data(contentsOf: tokenizer.open(in: root)))
    var next = try codec.encode(prompt)
    guard (1...64).contains(next.count) else { throw LabError("Enter 1–64 prompt tokens.") }
    var sequence = next
    try Task.checkCancellation()
    let session = try await Session.load(path, maxLoadBytes: 16_000_000, admission: admission)
    do {
      let ports = try await session.signature()
      let names = ports.outputs.map(\.name)
      var past: [String: Tensor] = [:]
      var offset = 0
      for step in 0..<32 {
        try Task.checkCancellation()
        var inputs: [String: Tensor] = [
          "input_ids": ids(next),
          "attention_mask": ids(Array(repeating: 1, count: offset + next.count)),
          "position_ids": ids(next.indices.map { Int64(offset + $0) }),
        ]
        for port in ports.inputs where port.name.hasPrefix("past_key_values.") {
          let key = "present." + port.name.dropFirst("past_key_values.".count)
          if step == 0, let shape = port.shape, shape.count == 4 {
            inputs[port.name] = Tensor([], shape: [1, shape[1], 0, shape[3]])
          } else if let cached = past[key] {
            inputs[port.name] = cached
          } else { throw LabError("Missing TinyStories cache.") }
        }
        past = try await session.run(inputs, outputs: names)
        try Task.checkCancellation()
        let vocab = 50257
        guard let logits = try past["logits"]?.floats(), logits.count == next.count * vocab else {
          throw LabError("Unexpected TinyStories output.")
        }
        let last = logits.suffix(vocab)
        guard last.allSatisfy(\.isFinite), let best = last.indices.max(by: { last[$0] < last[$1] }) else {
          throw LabError("Invalid TinyStories prediction.")
        }
        let id = Int64(best - last.startIndex)
        if id == 50256 { break }
        offset += next.count
        next = [id]
        sequence.append(id)
        let text = try codec.decode(sequence, skipSpecialTokens: true)
        await update(text)
      }
      await session.close()
    } catch {
      await session.close()
      throw error
    }
  }
}

struct StoryLab: View {
  let stories: Stories
  let root: URL
  let admission: HostAdmission
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @State private var prompt = "Once upon a time"
  @State private var story = ""
  @Environment(\.scenePhase) private var phase

  var body: some View {
    Section("TinyStories · CPU · up to 32 new tokens") {
      if FileManager.default.fileExists(atPath: stories.tokenizer.file(in: root).path) {
        TextField("Story prompt", text: $prompt).onChange(of: prompt) { _ in story = "" }
        Button("Generate story") {
          let input = prompt
          start {
            story = ""
            try await stories.generate(root: root, admission: admission, prompt: input) { text in
              if !Task.isCancelled { story = text }
            }
          }
        }
        if !story.isEmpty { Text(story).accessibilityIdentifier("story") }
      } else {
        Text("Missing tokenizer. Remove this entry and choose Download TinyStories.")
      }
    }
    .onChange(of: phase) { if $0 == .background { story = ""; prompt = "" } }
  }
}
