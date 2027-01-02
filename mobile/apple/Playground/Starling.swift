import PlaygroundKit
import AVFoundation
import NXRT
import NXRTHub
import NXRTWorkflow
import SwiftUI

// Keep the converter's filter history across microphone callbacks.
final class CaptionResampler {
  private let converter: AVAudioConverter
  init(rate: Int) throws {
    guard let src = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1),
          let dst = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
          let converter = AVAudioConverter(from: src, to: dst) else {
      throw LabError("Cannot resample this microphone. Try another input.")
    }
    self.converter = converter
  }

  func convert(_ block: [Float]) throws -> [Float] {
    let capacity = AVAudioFrameCount(Double(block.count) * 16000 / converter.inputFormat.sampleRate + 1024)
    guard let pcm = AVAudioPCMBuffer(pcmFormat: converter.inputFormat,
                                     frameCapacity: AVAudioFrameCount(max(1, block.count))),
          let output = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: capacity),
          let src = pcm.floatChannelData?[0], let dst = output.floatChannelData?[0] else {
      throw LabError("Cannot allocate microphone buffers. Free memory and retry.")
    }
    pcm.frameLength = AVAudioFrameCount(block.count)
    if !block.isEmpty { src.update(from: block, count: block.count) }
    let input = ConverterInput(pcm)
    var error: NSError?
    let result = converter.convert(to: output, error: &error) { _, status in
      if block.isEmpty { status.pointee = .endOfStream; return nil }
      return input.take(status, end: .noDataNow)
    }
    if let error { throw error }
    guard result != .error else { throw LabError("Microphone conversion failed. Start again.") }
    return Array(UnsafeBufferPointer(start: dst, count: Int(output.frameLength)))
  }
}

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

// Create and flush the platform converter on the sole producer task.
struct CaptionSource: AsyncSequence, Sendable {
  let blocks: SpeechStream.Blocks
  let rate: Int

  struct AsyncIterator: AsyncIteratorProtocol {
    var input: SpeechStream.Blocks.AsyncIterator
    let rate: Int
    var converter: CaptionResampler?
    var finished = false

    mutating func next() async throws -> [Float]? {
      if finished { return nil }
      if rate == 16000 { return try await input.next() }
      if converter == nil { converter = try CaptionResampler(rate: rate) }
      while let block = try await input.next() {
        let samples = try converter?.convert(block) ?? []
        if !samples.isEmpty { return samples }
      }
      finished = true
      let tail = try converter?.convert([]) ?? []
      return tail.isEmpty ? nil : tail
    }
  }

  func makeAsyncIterator() -> AsyncIterator {
    AsyncIterator(input: blocks.makeAsyncIterator(), rate: rate)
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
         : "Streams 16 kHz audio and retains recent text in memory. Finish to process the remaining samples.",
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
  var supportsCaptions: Bool { sampleRate == 16000 && (1...32000).contains(window) && (0...32000).contains(flush) && hop > 0 }
}

enum TransducerCaptions {
  typealias Update = @MainActor @Sendable (String, String) -> Void

  static func run(_ model: Model, entry: String?, profile: TransducerCapability, audio: [Float]?,
                  ready: SpeechStream.Ready, update: @escaping Update) async throws {
    guard profile.supportsCaptions else {
      throw LabError("Select a 16 kHz transducer with window and flush up to 32000 samples.")
    }
    let recognizer = try await model.prepareTransducer(entry: entry)
    try await SpeechStream.input(audio, ready: ready) { blocks, rate in
      let source = CaptionSource(blocks: blocks, rate: rate)
      try await recognizer.withSteps(source, sampleRate: 16000, maxWindowSamples: 32000,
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

/// Bind bundled workflow aliases to exact Hub paths. Only pins open local files.
struct CatalogFiles {
  let aliases: [String: HubArtifact]
  let samples: [HubArtifact]

  init(_ folder: String, _ selection: HubSelection) throws {
    struct Manifest: Decodable {
      let files: [String: String]
      let samples: [String]
    }
    let decoder = JSONDecoder()
    let url = try Speech.resource("workflows").appendingPathComponent(folder).appendingPathComponent("hub.json")
    let manifest = try decoder.decode(Manifest.self, from: Data(contentsOf: url))
    var pins = [String: HubArtifact]()
    for pin in selection.files {
      let path = try decoder.decode(HubFileLink.self, from: pin.descriptor).filename
      pins[path] = pin
    }
    func bind(_ path: String) throws -> HubArtifact {
      guard let pin = pins.removeValue(forKey: path) else {
        throw LabError("Missing or repeated Hub path: \(path)")
      }
      return pin
    }
    aliases = try manifest.files.mapValues(bind)
    samples = try manifest.samples.map(bind)
    guard pins.isEmpty else { throw LabError("Unexpected files in the installed example.") }
  }

  func open(in root: URL) throws -> [(URL, String)] {
    try aliases.map { (try $0.value.open(in: root), $0.key) }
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
    return try Stage.assemble(Speech.resource("workflows").appendingPathComponent("starlingEncoder/transducer.json"),
                              files: files + [(Speech.resource("starling_features.onnx.textproto"), "features.onnx.textproto")])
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
