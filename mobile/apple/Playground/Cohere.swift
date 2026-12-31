import PlaygroundKit
import Foundation
import NXRT
import NXRTWorkflow
import NXRTHub

struct Cohere {
  static func segmenter() throws -> Utterances {
    let policy = try Speech.resource("workflows").appendingPathComponent("nanoFeatures/utterances.json")
    return try Utterances(policy: Data(contentsOf: policy), sampleRate: 16000, maxSamples: 240000)
  }

  private static func recognize(_ event: Utterances.Event, with speech: SpeechModel) async throws -> (String, [String]) {
    let source = AsyncStream<[Float]> { stream in
      stream.yield(event.audio)
      stream.finish()
    }
    var options = SpeechModel.Options(sampleRate: 16000, maxWindowSamples: 240000)
    options.origin = event.start
    options.timing = event.final
    options.queueItems = 1
    options.inputBytes = event.audio.count * MemoryLayout<Float>.stride
    let caption = try await speech.withCaptions(source, options: options) { windows in
      var reader = windows.makeAsyncIterator()
      guard let window = try await reader.next(), try await reader.next() == nil else {
        throw LabError("Expected one caption per utterance. Check the speech window policy.")
      }
      return window
    }
    guard caption.stop != .length else { throw LabError("Nano reached its token limit. Try shorter phrases.") }
    if caption.stop == .noSpeech { return ("", []) }
    func stamp(_ sample: UInt64) -> String {
      let cs = Int(sample / 160)
      return String(format: "%02d:%02d.%02d", cs/6000, cs/100%60, cs%100)
    }
    let lines = (caption.units ?? []).map {
      "\(stamp($0.samples.lowerBound))–\(stamp($0.samples.upperBound))  \($0.text)"
    }
    return (caption.transcript.trimmingCharacters(in: .whitespacesAndNewlines), lines)
  }

  static func run(_ selection: HubSelection, root: URL, admission: ConcurrencyLimiter, sample: Bool,
                  timeline: @MainActor @Sendable (String) -> Void,
                  ready: SpeechStream.Ready, update: @MainActor @Sendable (String, String) -> Void) async throws {
    let files = try selection.open(in: root)
    var audio: [Float] = []
    if sample {
      let pins = try HubSelection(descriptor: Data(contentsOf: Speech.resource("starling.json")), maxBytes: Downloads.ceiling)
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
    let model = try await Model.inspect(directory, maxLoadBytes: 600_000_000, admission: admission)
    do {
      let speech = try await model.prepareSpeech()
      try await SpeechStream.input(sample ? audio : nil, ready: ready, capacity: 192) { blocks, rate in
        let converter = rate == 16000 ? nil : try CaptionResampler(rate: rate)
        let segment = try segmenter()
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
          let ratio = String(format: "%.3f", compute / Duration.seconds(Double(event.endExclusive) / 16000))
          await update(value, (event.final ? "Final" : "Draft") + " · Compute RTF " + ratio)
        }
        func ingest(_ block: [Float]) async throws {
          for i in stride(from: 0, to: block.count, by: segment.packetLimit) {
            let end = min(i + segment.packetLimit, block.count)
            try await emit(segment.push(Array(block[i..<end])))
          }
        }
        for try await block in blocks {
          try Task.checkCancellation()
          try await ingest(converter?.convert(block) ?? block)
        }
        if let converter { try await ingest(converter.convert([])) }
        try await emit(segment.finish())
      }
    } catch {
      await model.close()
      throw error
    }
    await model.close()
  }
}
