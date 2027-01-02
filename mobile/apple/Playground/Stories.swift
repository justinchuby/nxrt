import PlaygroundKit
import Foundation
import NXRT
import NXRTHub
import NXRTWorkflow
import NXRTModelSource
import SwiftUI

struct Stories: Sendable {
  struct Plan: Sendable {
    let choice: Model.GenerationChoice
    var output: Int { min(32, choice.maxRows) }
    // The final sampled token never needs to be fed back into the decoder.
    var prompt: Int { choice.maxRows - output + 1 }
  }

  private func withPlan<T: Sendable>(_ root: URL, _ admission: ConcurrencyLimiter,
                                     _ body: @Sendable (Model, Plan) async throws -> T) async throws -> T {
    try await Stage.withModel("tiny", model.open(in: root), maxLoadBytes: 16_000_000,
                              admission: admission, sidecar: (tokenizer.open(in: root), "text.json")) { package in
      // This demo requests greedy completion. A catalog can also offer sampling.
      let choices = package.generationChoices.filter { $0.name == "generate" }
      guard choices.count == 1, let choice = choices.first else {
        throw LabError("Expected one available generate interface.")
      }
      return try await body(package, Plan(choice: choice))
    }
  }

  func inspect(_ root: URL, _ admission: ConcurrencyLimiter) async throws -> Plan {
    try await ModelStore.shared.withLease(root) {
      try await withPlan(root, admission) { _, plan in plan }
    }
  }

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
    return try await withPlan(root, admission) { package, plan in
      let decoder = try await package.prepareTensors(entry: plan.choice.program)
      return try await decoder.withTokens(prompt, interface: plan.choice.name, maxPromptTokens: plan.prompt,
                                          maxNewTokens: plan.output, outputBytes: 1 << 20,
                                          rendering: .withPrompt) { snapshots in
        try await StreamTiming.consume(snapshots, started: start, admission: admission, update: update)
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
  @State private var plan: Stories.Plan?
  @State private var failure: String?
  @State private var story = ""
  @State private var timing: StreamTiming?
  @Environment(\.scenePhase) private var phase

  var body: some View {
    Section("TinyStories") {
      if !FileManager.default.fileExists(atPath: stories.tokenizer.file(in: root).path) {
        Text("Missing tokenizer. Remove this entry and choose Download TinyStories.")
      } else if let plan {
        Text("Story limit · \(plan.choice.maxRows) rows")
          .font(.footnote).accessibilityIdentifier("storyCapacity")
        Text("Up to \(plan.output) new tokens")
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
        Text(failure ?? "Checking generation…")
          .task(id: root) {
            do {
              let result = try await stories.inspect(root, admission)
              try Task.checkCancellation()
              plan = result
            } catch {
              if !Task.isCancelled { failure = error.localizedDescription }
            }
          }
      }
    }
    .onChange(of: phase) { if $0 == .background { story = ""; timing = nil } }
  }
}
