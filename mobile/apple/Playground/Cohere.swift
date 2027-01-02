import PlaygroundKit
import Foundation
import NXRT
import NXRTWorkflow
import NXRTHub

extension CaptionPlan {
  static func nano(_ selection: HubSelection, _ root: URL) -> Self {
    Self(title: "Continuous captions · Cohere Transcribe 2 Nano",
         help: "Auto-detects 14 languages. Drafts refresh as you speak and finalize after a pause or 15 seconds. Sample downloads three WAVs on first use (license unspecified).",
         limit: 600_000_000, source: .staged {
      let assets = try CatalogFiles("nanoFeatures", selection).open(in: root)
      let metadata = try Speech.resource("workflows").appendingPathComponent("nanoFeatures/paired.json")
      return try Stage.assemble(metadata, files: assets)
    }, sampleAudio: {
      var audio: [Float] = []
      let pins = try HubSelection(descriptor: Data(contentsOf: Speech.resource("starling.json")), maxBytes: HubInstaller.ceiling)
      let folder = URL.cachesDirectory.appendingPathComponent("nxrt-caption-samples")
      for pin in try CatalogFiles("starlingEncoder", pins).samples {
        let file: URL
        if let cached = try? pin.open(in: folder) { file = cached }
        else { file = try await pin.download(to: folder) }
        audio += try Speech.waveform(file, maxFrames: 240000).floats() + [Float](repeating: 0, count: 32000)
      }
      return audio
    })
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
      guard let policy = binding.utterances, (8000...192000).contains(policy.sampleRate) else {
        throw LabError("Select an 8–192 kHz utterance policy.")
      }
      let (speech, segment) = try await model.prepareUtterances(
        entry: binding.entry, sampleRate: policy.sampleRate, maxSamples: min(960000, Int(policy.sampleRate) * 60))
      try await SpeechStream.input(audio, ready: ready, capacity: 192) { blocks, rate in
        let source = try ResampledPCM(blocks, from: UInt32(rate), to: policy.sampleRate)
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
