import PlaygroundKit
import Foundation
import NXRT
import NXRTWorkflow
import NXRTHub

struct Cohere {
  static func run(_ selection: HubSelection, root: URL, admission: ConcurrencyLimiter, sample: Bool,
                  timeline: @MainActor @Sendable (String) -> Void,
                  ready: SpeechStream.Ready, update: @MainActor @Sendable (String, String) -> Void) async throws {
    let files = try selection.open(in: root)
    var audio: [Float] = []
    if sample {
      let pins = try HubSelection(descriptor: Data(contentsOf: Speech.resource("starling.json")), maxBytes: HubInstaller.ceiling)
      let folder = URL.cachesDirectory.appendingPathComponent("nxrt-caption-samples")
      for pin in pins.files.dropFirst(4) {
        let file: URL
        if let cached = try? pin.open(in: folder) { file = cached }
        else { file = try await pin.download(to: folder) }
        audio += try Speech.waveform(file, maxFrames: 240000).floats() + [Float](repeating: 0, count: 32000)
      }
    }
    guard files.count == 6 else { throw LabError("Reinstall all six caption model files.") }
    let metadata = try Speech.resource("workflows").appendingPathComponent("nanoFeatures/paired.json")
    var assets = (0..<4).map { (files[$0], selection.files[$0].url.lastPathComponent) }
    assets += [(files[4], "tokenizer.json"), (files[5], "alignment_tokenizer.json")]
    let directory = try Stage.assemble(metadata, files: assets)
    defer { try? FileManager.default.removeItem(at: directory) }
    try await UtteranceCaptions.run(directory, entry: "captions", limit: 600_000_000, admission: admission,
                                    audio: sample ? audio : nil, timeline: timeline, ready: ready, update: update)
  }
}

enum UtteranceCaptions {
  private static func recognize(_ event: Utterances.Event, with speech: SpeechModel) async throws -> (String, [String]) {
    let caption = try await speech.caption(event)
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

  static func run(_ path: URL, entry: String, limit: Int, admission: ConcurrencyLimiter, audio: [Float]?,
                  timeline: @MainActor @Sendable (String) -> Void, ready: SpeechStream.Ready,
                  update: @MainActor @Sendable (String, String) -> Void) async throws {
    let model = try await Model.inspect(path, maxLoadBytes: limit, admission: admission)
    do {
      let (speech, segment) = try await model.prepareUtterances(entry: entry, sampleRate: 16000, maxSamples: 960000)
      try await SpeechStream.input(audio, ready: ready, capacity: 192) { blocks, rate in
        let converter = rate == 16000 ? nil : try CaptionResampler(rate: rate)
        var committed = ""
        var stamps: [String] = []
        var compute = Duration.zero
        func emit(_ event: Utterances.Event?) async throws {
          guard let event else { return }
          try Task.checkCancellation()
          let start = ContinuousClock.now
          let (phrase, lines) = try await recognize(event, with: speech)
          if !lines.isEmpty {
            stamps = Array((stamps + lines).suffix(128))
            await timeline(stamps.joined(separator: "\n"))
          }
          compute += start.duration(to: .now)
          let value = String([committed, phrase].filter { !$0.isEmpty }.joined(separator: "\n").suffix(1600))
          if event.final { committed = value }
          let ratio = String(format: "%.3f", compute / Duration.seconds(Double(event.endExclusive) / Double(event.sampleRate)))
          await update(value, (event.final ? "Final" : "Draft") + " · Compute RTF " + ratio)
        }
        for try await block in blocks {
          try Task.checkCancellation()
          try await segment.consume(converter?.convert(block) ?? block, emit: emit)
        }
        if let converter { try await segment.consume(converter.convert([]), emit: emit) }
        try await emit(segment.finish())
      }
    } catch {
      await model.close()
      throw error
    }
    await model.close()
  }
}
