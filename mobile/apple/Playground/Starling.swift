import AVFoundation
import NXRT
import NXRTHub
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
  static let hopSamples = 5120
  private static let hop = Duration.seconds(Double(hopSamples) / 16000)
  private(set) var steps = 0
  private(set) var slow = 0
  private(set) var longest = Duration.zero
  private var total = Duration.zero

  mutating func record(_ elapsed: Duration) {
    steps += 1
    total += elapsed
    longest = max(longest, elapsed)
    if elapsed > Self.hop { slow += 1 }
  }

  var factor: Double? { steps == 0 ? nil : (total / Self.hop) / Double(steps) }

  var summary: String {
    guard let factor else { return "" }
    let ratio = String(format: "%.3f", factor)
    let peak = Int((longest / .milliseconds(1)).rounded())
    return "Compute RTF \(ratio) · \(steps) steps\n\(slow) over 320 ms · slowest \(peak) ms"
  }
}

private struct Starling {
  typealias Update = @MainActor @Sendable (String, String) -> Void
  private var timing = CaptionTiming()
  let front, encoder, decoder, joiner: Session
  let tokens: [String]
  let outputs: [String]
  var state: [String: Tensor] = [:]
  var prediction: Tensor?
  var last: Int64 = 0
  var blanks = 0
  var text = ""
  private var pcm = [Float](repeating: 0, count: 120)
  private var first = true

  init(_ sessions: [Session], tokens: [String]) async throws {
    (front, encoder, decoder, joiner) = (sessions[0], sessions[1], sessions[2], sessions[3])
    self.tokens = tokens
    let signature = try await encoder.signature()
    outputs = signature.outputs.map(\.name)
    for port in signature.inputs where port.name != "x" {
      guard let shape = port.shape else { throw LabError("Missing Starling cache shape. Reinstall the model.") }
      let dims = shape.map { $0 < 0 ? 1 : $0 }
      let size = Int(dims.reduce(1, *)) * (port.dataType == 7 ? 8 : 4)
      state[port.name] = Tensor(dataType: port.dataType, shape: dims, bytes: Data(count: size))
    }
    prediction = try await decode(-1, 0)
  }

  private func decode(_ previous: Int64, _ current: Int64) async throws -> Tensor {
    let y = try Tensor(int64: [previous, current], shape: [1, 2])
    guard let d = try await decoder.run(["y": y], outputs: ["decoder_out"])["decoder_out"] else {
      throw LabError("Missing Starling prediction. Reinstall the model.")
    }
    return d
  }

  // 45 fbank frames per pass, advancing by 32. Retain the lookahead for the next pass.
  mutating func push(_ block: [Float], flushing: Bool = false, update: Update) async throws {
    pcm.append(contentsOf: block)
    while pcm.count >= 7440 {
      try Task.checkCancellation()
      if first {
        for i in 0..<120 { pcm[i] = pcm[239 - i] }
        first = false
      }
      let before = text
      let window = Array(pcm.prefix(7440))
      pcm.removeFirst(CaptionTiming.hopSamples)
      let start = ContinuousClock.now
      let input = Tensor(window, shape: [7440])
      let x = try await front.run(["pcm": input], outputs: ["x"])
      let result = try await encoder.run(state.merging(x) { _, new in new }, outputs: outputs)
      for key in state.keys { state[key] = result["new_" + key] }
      guard let frames = try result["encoder_out"]?.floats(), frames.count == 8 * 512 else {
        throw LabError("Unexpected Starling encoder width. Reinstall the model.")
      }
      for i in stride(from: 0, to: frames.count, by: 512) {
        try Task.checkCancellation()
        let frame = Tensor(Array(frames[i..<i+512]), shape: [1, 512])
        guard let prediction else { throw LabError("Missing Starling decoder state. Start again.") }
        let output = try await joiner.run(["encoder_out": frame, "decoder_out": prediction], outputs: ["logit"])
        guard let scores = try output["logit"]?.floats(), scores.count == tokens.count,
              let best = scores.indices.max(by: { scores[$0] < scores[$1] }) else {
          throw LabError("Starling vocabulary mismatch. Reinstall the model.")
        }
        if best == 0 || best == 10 { blanks = min(30, blanks + 1); continue }
        self.prediction = try await decode(last, Int64(best))
        last = Int64(best)
        if best > 10 {
          if blanks >= 30 && !text.isEmpty { text += "\n" }
          let piece = tokens[best].replacingOccurrences(of: "▁", with: " ")
          text += text.isEmpty || text.hasSuffix("\n") ? String(piece.drop(while: { $0 == " " })) : piece
          text = String(text.suffix(1600))
          blanks = 0
        }
      }
      if !flushing { timing.record(start.duration(to: .now)) }
      if !flushing || before != text { await update(text, timing.summary) }
    }
  }

  static func run(_ selection: HubSelection, root: URL, admission: HostAdmission, sample: Bool,
                  ready: SpeechStream.Ready, update: Update) async throws {
    let files = try selection.open(in: root)
    // Only the first 16,000 IDs are joiner classes. The last 16 are disambiguation symbols.
    let tokens = try String(contentsOf: files[3], encoding: .utf8).split(separator: "\n").prefix(16000).map {
      String($0.prefix(while: { $0 != " " }))
    }
    let audio: [Float]? = sample ? try files.dropFirst(4).flatMap {
      try Speech.waveform($0, maxFrames: 240000).floats() + [Float](repeating: 0, count: 32000)
    } : nil
    var sessions: [Session] = []
    do {
      let feature = try Speech.resource("starling_features.onnx.textproto")
      for url in [feature] + files.prefix(3) {
        try Task.checkCancellation()
        sessions.append(try await Session.load(url, maxLoadBytes: 300_000_000, admission: admission))
      }
      var model = try await Starling(sessions, tokens: tokens)
      try await SpeechStream.input(audio, ready: ready) { blocks, rate in
        let converter = rate == 16000 ? nil : try CaptionResampler(rate: rate)
        for try await block in blocks {
          try Task.checkCancellation()
          try await model.push(converter?.convert(block) ?? block, update: update)
        }
        try Task.checkCancellation()
        let tail = try converter?.convert([]) ?? []
        try await model.push(tail + [Float](repeating: 0, count: 16000), flushing: true, update: update)
      }
    } catch {
      for session in sessions { await session.close() }
      throw error
    }
    for session in sessions { await session.close() }
  }
}

struct CaptionLab: View {
  static let nano = try? HubSelection(descriptor: Data(contentsOf: Speech.resource("cohere.json")), maxBytes: Downloads.ceiling)
  private var nanoSelected: Bool { selection.files.first?.url == Self.nano?.files.first?.url }
  static let pins = try? HubSelection(descriptor: Data(contentsOf: Speech.resource("starling.json")), maxBytes: Downloads.ceiling)
  let selection: HubSelection
  let root: URL
  let admission: HostAdmission
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Binding var control: SpeechControl?
  @Environment(\.scenePhase) private var phase
  @State private var text = ""
  @State private var status = ""
  @State private var metrics = ""
  @State private var stamps = ""
  @State private var expanded = false

  var body: some View {
    Section(nanoSelected ? "Continuous captions · Cohere Transcribe 2 Nano" : "Continuous captions · Starling") {
      if control == nil {
        Text(nanoSelected ? "Auto-detects 14 languages. Drafts refresh as you speak and finalize after a pause or 15 seconds. Sample downloads three WAVs on first use (license unspecified)." : "Chinese, English, Japanese, Arabic, Indonesian, Russian, Thai and Vietnamese. Keeps listening through pauses. Recent text stays in memory.").font(.footnote)
        Button("Stream three languages") { begin(sample: true) }
        Button("Start continuous captions") { begin(sample: false) }
      }
      if !status.isEmpty { Text(status) }
      if control == nil && !metrics.isEmpty {
        Text(metrics).font(.footnote).monospacedDigit().accessibilityIdentifier("captionTiming")
      }
      if control == nil && !stamps.isEmpty {
        Button("Word & token timestamps") { expanded.toggle() }
        if expanded {
          Text(stamps).monospacedDigit().textSelection(.enabled).accessibilityIdentifier("nanoTimeline")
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
          status = sample ? "Streaming Chinese, English and Japanese…" : "Listening…"
        }
        let update: Starling.Update = { value, timing in
          guard !Task.isCancelled && phase == .active else { return }
          metrics = timing
          text = value
          if case .active(let label, let finish, _, _) = control {
            control = .active(label, finish, captions: String(value.suffix(200)), timing: metrics)
          }
        }
        if nanoSelected {
          try await Cohere.run(selection, root: root, admission: admission, sample: sample, timeline: { lines in
            if !Task.isCancelled && phase == .active { stamps = lines }
          }, ready: ready, update: update)
        } else {
          try await Starling.run(selection, root: root, admission: admission, sample: sample, ready: ready, update: update)
        }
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
