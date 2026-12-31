import PlaygroundKit
import Foundation
import NXRT
import NXRTHub
import NXRTWorkflow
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

  func generate(root: URL, admission: ConcurrencyLimiter, prompt: String,
                update: @MainActor @Sendable @escaping (String) -> Void) async throws -> StreamTiming {
    let start = ContinuousClock.now
    guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, prompt.utf8.count <= 1024 else {
      throw LabError("Enter 1–1024 bytes of text.")
    }
    return try await Stage.withModel("tiny", model.open(in: root), maxLoadBytes: 16_000_000,
                                     admission: admission, sidecar: (tokenizer.open(in: root), "text.json")) { package in
      let decoder = try await package.prepareTensors()
      return try await decoder.withTokens(prompt, interface: "generate", maxPromptTokens: Self.promptLimit,
                                          maxNewTokens: Self.generationLimit, outputBytes: 1 << 20,
                                          rendering: .withPrompt) { snapshots in
        var timing = StreamTiming()
        for try await step in snapshots {
          try Task.checkCancellation()
          if timing.arrivals.isEmpty, step.elapsed > .zero {
            timing.prefillRate = Double(step.consumed) / (step.elapsed / .seconds(1))
          }
          timing.cacheSummary = "Retained KV · \(step.consumed) rows · \(step.feedbackBytes) B"
          timing.record(at: (ContinuousClock.now - start) / .seconds(1), hasText: step.changed)
          if !step.stopped, let text = step.text { await update(text) }
        }
        return timing
      }
    }
  }
}

struct StoryLab: View {
  let stories: Stories
  let root: URL
  let admission: ConcurrencyLimiter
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
