import PlaygroundKit
import Foundation
import NXRT
import NXRTHub
import NXRTWorkflow
import SwiftUI

// The overlapping lookahead is read again on the next step. Only the hop advances audio.
struct CaptionTiming: Sendable {
  let hop: Duration
  private(set) var steps = 0
  private(set) var slow = 0
  private(set) var longest = Duration.zero
  private var total = Duration.zero

  mutating func record(_ elapsed: Duration) {
    steps += 1
    total += elapsed
    longest = max(longest, elapsed)
    if elapsed > hop { slow += 1 }
  }

  var factor: Double? { steps == 0 ? nil : (total / hop) / Double(steps) }

  var summary: String {
    guard let factor else { return "" }
    let ratio = String(format: "%.3f", factor)
    let peak = Int((longest / .milliseconds(1)).rounded())
    return "Compute RTF \(ratio) · \(steps) steps\n\(slow) over \(Int((hop / .milliseconds(1)).rounded())) ms · slowest \(peak) ms"
  }
}

struct CaptionPlan: Sendable {
  enum Source: Sendable {
    case staged(@Sendable () throws -> URL)
    case installed(@Sendable () async throws -> URL, String)
  }

  let title: String
  let help: String
  let limit: Int
  let source: Source
  let sampleAudio: @Sendable () async throws -> [Float]

  var sampleLabel: String {
    if case .installed = source { return "Stream sample" }
    return "Stream three languages"
  }

  static func package(_ open: @escaping @Sendable () async throws -> URL, _ entry: String,
                      _ limit: Int, segmented: Bool) -> Self {
    Self(title: "Continuous captions", help: segmented
         ? "Drafts update while you speak. A pause or the package clip limit finalizes the text."
         : "Streams audio and retains recent text in memory. Finish to process the remaining samples.",
         limit: limit, source: .installed(open, entry),
         sampleAudio: { try Speech.waveform(Speech.resource("brother.wav")).floats() })
  }

  func run(admission: ConcurrencyLimiter, sample: Bool,
           timeline: @MainActor @Sendable (String) -> Void, ready: SpeechStream.Ready,
           update: @escaping TransducerCaptions.Update) async throws {
    let audio = sample ? try await sampleAudio() : nil
    let path: URL
    let entry: String?
    switch source {
    case .installed(let open, let name):
      path = try await open()
      entry = name
    case .staged(let assemble):
      path = try assemble()
      entry = nil
    }
    defer {
      if case .staged = source { try? FileManager.default.removeItem(at: path) }
    }
    try await LiveCaptions.run(path, entry: entry, limit: limit, admission: admission,
                               audio: audio, timeline: timeline, ready: ready, update: update)
  }
}

extension TransducerCapability {
  var supportsCaptions: Bool { (8000...192000).contains(sampleRate) && (1...32000).contains(window) && (0...32000).contains(flush) && hop > 0 }
}

enum TransducerCaptions {
  typealias Update = @MainActor @Sendable (String, String) -> Void

  static func run(_ model: Model, entry: String?, profile: TransducerCapability, audio: [Float]?,
                  ready: SpeechStream.Ready, update: @escaping Update) async throws {
    guard profile.supportsCaptions else {
      throw LabError("Select an 8–192 kHz transducer with window and flush up to 32000 samples.")
    }
    let recognizer = try await model.prepareTransducer(entry: entry)
    try await SpeechStream.input(audio, ready: ready) { blocks, rate in
      let source = try ResampledPCM(blocks, from: UInt32(rate), to: profile.sampleRate)
      try await recognizer.withSteps(source, sampleRate: profile.sampleRate, maxWindowSamples: 32000,
                                     lineBreakAfter: 30) { steps in
        var timing = CaptionTiming(hop: .seconds(Double(profile.hop) / Double(profile.sampleRate)))
        var text = ""
        for try await step in steps {
          text = String((text + step.delta).suffix(1600))
          if !step.flushing { timing.record(step.elapsed) }
          if !step.flushing || !step.delta.isEmpty { await update(text, timing.summary) }
        }
      }
    }
  }

}

extension CaptionPlan {
  static func starling(_ selection: HubSelection, _ root: URL) -> Self {
    Self(title: "Continuous captions · Starling",
         help: "Chinese, English, Japanese, Arabic, Indonesian, Russian, Thai and Vietnamese. Keeps listening through pauses. Recent text stays in memory.",
         limit: 300_000_000, source: .staged {
      try stage(CatalogFiles("starlingEncoder", selection).open(in: root))
    }, sampleAudio: {
      try CatalogFiles("starlingEncoder", selection).samples.flatMap {
        try Speech.waveform($0.open(in: root), maxFrames: 240000).floats() + [Float](repeating: 0, count: 32000)
      }
    })
  }

  static func stage(_ files: [(URL, String)]) throws -> URL {
    return try Stage.assembleBundled("starlingEncoder/transducer", files: files)
  }
}

struct CaptionLab: View {
  let plan: CaptionPlan
  let admission: ConcurrencyLimiter
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Binding var control: SpeechControl?
  @Environment(\.scenePhase) private var phase
  @State private var text = ""
  @State private var status = ""
  @State private var metrics = ""
  @State private var stamps = ""
  @State private var expanded = false

  var body: some View {
    Section(plan.title) {
      if control == nil {
        Text(plan.help).font(.footnote)
        Button(plan.sampleLabel) { begin(sample: true) }
        Button("Start continuous captions") { begin(sample: false) }
      }
      if !status.isEmpty { Text(status) }
      if control == nil && !metrics.isEmpty {
        Text(metrics).font(.footnote).monospacedDigit().accessibilityIdentifier("captionTiming")
      }
      if control == nil && !stamps.isEmpty {
        Button("Word & token timestamps") { expanded.toggle() }
        if expanded {
          Text(stamps).monospacedDigit().textSelection(.enabled).accessibilityIdentifier("captionTimeline")
        }
      }
      if control == nil && !text.isEmpty { Text(text).textSelection(.enabled).accessibilityIdentifier("captions") }
    }
    .onChange(of: phase) { if $0 == .background { text = ""; status = ""; metrics = ""; stamps = "" } }
  }

  private func begin(sample: Bool) {
    start {
      text = ""
      stamps = ""
      expanded = false
      status = ""
      metrics = ""
      if !sample {
        try await SpeechStream.authorize()
        while phase == .inactive { try await Task.sleep(for: .milliseconds(50)) }
      }
      guard phase == .active else { return }
      control = .preparing
      defer { control = nil }
      do {
        let ready: SpeechStream.Ready = { finish in
          guard !Task.isCancelled else { return }
          control = .active("Finish captions", finish)
          status = sample ? "Streaming sample…" : "Listening…"
        }
        let update: TransducerCaptions.Update = { value, timing in
          guard !Task.isCancelled && phase == .active else { return }
          metrics = timing
          text = value
          if case .active(let label, let finish, _, _) = control {
            control = .active(label, finish, captions: String(value.suffix(200)), timing: metrics)
          }
        }
        try await plan.run(admission: admission, sample: sample, timeline: { lines in
          if !Task.isCancelled && phase == .active { stamps = lines }
        }, ready: ready, update: update)
        try Task.checkCancellation()
        status = text.isEmpty ? "No speech detected" : "Captions complete"
      } catch {
        metrics = ""
        status = ""
        throw error
      }
    }
  }
}
