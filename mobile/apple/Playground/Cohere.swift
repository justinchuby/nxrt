import PlaygroundKit
import Foundation
import NXRT
import NXRTWorkflow
import NXRTHub

struct Cohere {
  static func run(_ selection: HubSelection, root: URL, admission: ConcurrencyLimiter, sample: Bool,
                  timeline: @MainActor @Sendable (String) -> Void,
                  ready: SpeechStream.Ready, update: @escaping TransducerCaptions.Update) async throws {
    let assets = try CatalogFiles("nanoFeatures", selection).open(in: root)
    var audio: [Float] = []
    if sample {
      let pins = try HubSelection(descriptor: Data(contentsOf: Speech.resource("starling.json")), maxBytes: HubInstaller.ceiling)
      let folder = URL.cachesDirectory.appendingPathComponent("nxrt-caption-samples")
      for pin in try CatalogFiles("starlingEncoder", pins).samples {
        let file: URL
        if let cached = try? pin.open(in: folder) { file = cached }
        else { file = try await pin.download(to: folder) }
        audio += try Speech.waveform(file, maxFrames: 240000).floats() + [Float](repeating: 0, count: 32000)
      }
    }
    let metadata = try Speech.resource("workflows").appendingPathComponent("nanoFeatures/paired.json")
    let directory = try Stage.assemble(metadata, files: assets)
    defer { try? FileManager.default.removeItem(at: directory) }
    try await LiveCaptions.run(directory, limit: 600_000_000, admission: admission,
                                    audio: sample ? audio : nil, timeline: timeline, ready: ready, update: update)
  }
}

enum LiveCaptions {
  private static func format(_ caption: CaptionWindow) throws -> (String, [String]) {
    guard caption.stop != .length else { throw LabError("Speech recognition reached its token limit. Try shorter phrases.") }
    if caption.stop == .noSpeech { return ("", []) }
    func stamp(_ sample: UInt64) -> String {
      let rate = UInt64(caption.sampleRate)
      let cs = Int(sample / rate * 100 + sample % rate * 100 / rate)
      return String(format: "%02d:%02d.%02d", cs/6000, cs/100%60, cs%100)
    }
    let lines = (caption.units ?? []).map {
      "\(stamp($0.samples.lowerBound))–\(stamp($0.samples.upperBound))  \($0.text)"
    }
    return (caption.transcript.trimmingCharacters(in: .whitespacesAndNewlines), lines)
  }

  static func run(_ path: URL, entry: String? = nil, limit: Int, admission: ConcurrencyLimiter, audio: [Float]?,
                  timeline: @MainActor @Sendable (String) -> Void, ready: SpeechStream.Ready,
                  update: @escaping TransducerCaptions.Update) async throws {
    try await Model.withInspected(path, maxLoadBytes: limit, admission: admission) { model in
      guard let binding = model.captionInterface(entry: entry) else {
        throw LabError("Select one available live caption interface.")
      }
      if let profile = binding.transducer {
        return try await TransducerCaptions.run(model, entry: binding.entry, profile: profile,
                                               audio: audio, ready: ready, update: update)
      }
      let (speech, segment) = try await model.prepareUtterances(entry: binding.entry, sampleRate: 16000, maxSamples: 960000)
      try await SpeechStream.input(audio, ready: ready, capacity: 192) { blocks, rate in
        let source = CaptionSource(blocks: blocks, rate: rate)
        var committed = ""
        var stamps: [String] = []
        var compute = Duration.zero
        try await segment.transcribe(source, with: speech) { event in
          let (phrase, lines) = try format(event.window)
          if !lines.isEmpty {
            stamps = Array((stamps + lines).suffix(128))
            await timeline(stamps.joined(separator: "\n"))
          }
          compute += event.elapsed
          let value = String([committed, phrase].filter { !$0.isEmpty }.joined(separator: "\n").suffix(1600))
          if event.final { committed = value }
          let ratio = String(format: "%.3f", compute / Duration.seconds(Double(event.endExclusive) / Double(event.window.sampleRate)))
          await update(value, (event.final ? "Final" : "Draft") + " · Compute RTF " + ratio)
        }
      }
    }
  }
}
