import Foundation
import NXRT
import NXRTHub
import NXRTText
import SwiftUI

struct Stories: Sendable {
  static let promptLimit = 64
  static let generationLimit = 32
  static let maxRows = promptLimit + generationLimit - 1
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

  // Only this pinned demo knows which tensor inputs carry KV and their axes.
  static func cacheEstimate(_ signature: ModelSignature, from: Int, to: Int) -> String {
    let unknown = "KV payload estimate unavailable"
    let cache = signature.inputs.filter { $0.name.hasPrefix("past_key_values.") }
    var begin: [Int64: Int64] = [:], end: [Int64: Int64] = [:]
    for port in cache {
      guard let shape = port.shape, shape.count == 4, shape[2] < 0, shape[2] != shape[0],
            shape[0] == 1 || shape[0] < 0 else { return unknown }
      if shape[0] < 0 { begin[shape[0]] = 1; end[shape[0]] = 1 }
      begin[shape[2]] = Int64(from)
      end[shape[2]] = Int64(to)
    }
    guard let change = try? signature.inputPayloadChange(names: Set(cache.map(\.name)), from: begin, to: end),
          let bytes = change.after.inputBytes, let growth = change.deltaBytes else { return unknown }
    return "KV estimate · \(to) rows · \(bytes) B (+\(growth) B since \(from) rows) · excludes workspace"
  }

  private func ids(_ values: [Int64]) throws -> Tensor {
    try Tensor(int64: values, shape: [1, Int64(values.count)])
  }

  func generate(root: URL, admission: HostAdmission, prompt: String, update: @MainActor @Sendable (String) -> Void) async throws -> StreamTiming {
    let start = ContinuousClock.now
    var timing = StreamTiming()
    guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, prompt.utf8.count <= 1024 else {
      throw LabError("Enter 1–1024 bytes of text.")
    }
    let path = try model.open(in: root)
    let codec = try Tokenizer(json: Data(contentsOf: tokenizer.open(in: root)))
    var next = try codec.encode(prompt)
    guard (1...Self.promptLimit).contains(next.count) else { throw LabError("Enter 1–64 prompt tokens.") }
    var sequence = next
    try Task.checkCancellation()
    let session = try await Session.load(path, maxLoadBytes: 16_000_000, admission: admission)
    do {
      let ports = try await session.signature()
      let promptRows = next.count
      let names = ports.outputs.map(\.name)
      var past: [String: Tensor] = [:]
      var offset = 0
      var previous = try codec.decode(sequence, skipSpecialTokens: true)
      for step in 0..<Self.generationLimit {
        try Task.checkCancellation()
        var inputs: [String: Tensor] = try [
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
        let runStart = ContinuousClock.now
        past = try await session.run(inputs, outputs: names)
        if step == 0 {
          let seconds = (ContinuousClock.now - runStart) / .seconds(1)
          if seconds > 0 { timing.prefillRate = Double(next.count) / seconds }
        }
        try Task.checkCancellation()
        let rows = offset + next.count
        let vocab = 50257
        guard let logits = try past["logits"]?.floats(), logits.count == next.count * vocab else {
          throw LabError("Unexpected TinyStories output.")
        }
        let last = logits.suffix(vocab)
        guard last.allSatisfy(\.isFinite), let best = last.indices.max(by: { last[$0] < last[$1] }) else {
          throw LabError("Invalid TinyStories prediction.")
        }
        let id = Int64(best - last.startIndex)
        if id == 50256 || step == Self.generationLimit - 1 {
          let bytes = past.filter { $0.key.hasPrefix("present.") }.values.reduce(0) { $0 + $1.bytes.count }
          timing.cacheSummary = Self.cacheEstimate(ports, from: promptRows, to: rows)
            + "\nReturned KV · \(bytes) B"
        }
        if id == 50256 {
          timing.record(at: (ContinuousClock.now - start) / .seconds(1), hasText: false)
          break
        }
        offset += next.count
        next = [id]
        sequence.append(id)
        let text = try codec.decode(sequence, skipSpecialTokens: true)
        timing.record(at: (ContinuousClock.now - start) / .seconds(1), hasText: text != previous)
        previous = text
        await update(text)
      }
      try Task.checkCancellation()
      await session.close()
      return timing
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
  @Binding var prompt: String
  @State private var story = ""
  @State private var timing: StreamTiming?
  @Environment(\.scenePhase) private var phase

  var body: some View {
    Section("TinyStories · CPU · up to 32 new tokens") {
      if FileManager.default.fileExists(atPath: stories.tokenizer.file(in: root).path) {
        TextField("Story prompt", text: $prompt).onChange(of: prompt) { _ in story = ""; timing = nil }
        Button("Generate story") {
          let input = prompt
          start {
            story = ""
            timing = nil
            let measured = try await stories.generate(root: root, admission: admission, prompt: input) { text in
              if !Task.isCancelled { story = text }
            }
            try Task.checkCancellation()
            timing = measured
          }
        }
        if !story.isEmpty { Text(story).accessibilityIdentifier("story") }
        if let timing { Text(timing.summary).font(.caption).accessibilityIdentifier("storyTiming") }
      } else {
        Text("Missing tokenizer. Remove this entry and choose Download TinyStories.")
      }
    }
    .onChange(of: phase) { if $0 == .background { story = ""; timing = nil } }
  }
}
