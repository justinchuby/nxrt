import PlaygroundKit
import AVFoundation
import NXRT
import NXRTWorkflow
import NXRTHub
import SwiftUI
import UniformTypeIdentifiers

private enum SpeechError: LocalizedError {
  case audio, model
  var errorDescription: String? {
    switch self {
    case .audio: "Choose a mono 16 kHz PCM16 WAV recording from 0.1 to 10 seconds."
    case .model: "Expected NeMo English CTC scores and matching token list."
    }
  }
}

struct SpeechTiming {
  let frames: Int64
  let input, preparation, recognition, cleanup: Duration
  var rate = 16000

  var audioSeconds: Double { Double(frames) / Double(rate) }
  var elapsed: Duration { input + preparation + recognition + cleanup }
  var realTimeFactor: Double { elapsed / .seconds(audioSeconds) }

  var summary: String {
    func ms(_ duration: Duration) -> String { String(format: "%.1f", duration / .milliseconds(1)) }
    let ratio = String(format: "%.3f", realTimeFactor)
    return """
    Audio \(Int((audioSeconds * 1000).rounded())) ms · total \(ms(elapsed)) ms · RTF \(ratio)
    Input and verification \(ms(input)) ms · preparation \(ms(preparation)) ms
    Recognition \(ms(recognition)) ms · cleanup \(ms(cleanup)) ms
    """
  }
}

struct Transcript {
  let text: String
  let timing: SpeechTiming?
}

enum CTCSource: Sendable {
  case catalog(HubArtifact, URL)
  case package(@Sendable () async throws -> URL, String?, Int, Int, rate: Int)

  var maxSamples: Int {
    if case .package(_, _, _, let cap, _) = self { return cap }
    return 160_000
  }

  var rate: Int {
    if case .package(_, _, _, _, let rate) = self { return rate }
    return 16000
  }

  var isCatalog: Bool {
    if case .catalog = self { return true }
    return false
  }

  func open() async throws -> URL {
    switch self {
    case .catalog(let pin, let root): return try pin.open(in: root)
    case .package(let resolve, _, _, _, _): return try await resolve()
    }
  }

  func withRecognizer<T: Sendable>(_ path: URL, admission: ConcurrencyLimiter,
                                   _ body: @Sendable (CTCModel) async throws -> T) async throws -> T {
    switch self {
    case .catalog: return try await Speech.withCTC(path, admission: admission, body)
    case .package(_, let entry, let limit, _, _):
      return try await Speech.withPreparedCTC(path, entry: entry, limit: limit, admission: admission, body)
    }
  }

  func check(_ count: Int) throws {
    guard count <= maxSamples else {
      throw LabError("This entry accepts up to \(maxSamples) samples. Choose a shorter recording.")
    }
  }
}

enum Speech {
  static func resource(_ name: String) throws -> URL {
    guard let url = Bundle.main.url(forResource: name, withExtension: nil) else { throw SpeechError.model }
    return url
  }

  static func waveform(_ url: URL, maxFrames: Int64 = 160_000) throws -> Tensor {
    let audio = try recording(url, fixedFrames: maxFrames)
    return Tensor(audio.samples, shape: [1, Int64(audio.samples.count)])
  }

  // Fixed-rate tensor and catalog callers keep their original 16 kHz contract.
  static func recording(_ url: URL, fixedFrames: Int64? = nil) throws -> (samples: [Float], rate: UInt32) {
    let scoped = url.startAccessingSecurityScopedResource()
    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
    let format = file.fileFormat
    let invalid: any Error = fixedFrames == nil
      ? LabError("Choose a mono PCM16 WAV at 8–96 kHz from 0.1 to 10 seconds.")
      : SpeechError.audio
    guard let rate = UInt32(exactly: format.sampleRate), (8000...96000).contains(rate),
          fixedFrames == nil || rate == 16000, format.channelCount == 1,
          format.commonFormat == .pcmFormatInt16,
          file.length >= (Int64(rate) + 9) / 10, file.length <= (fixedFrames ?? Int64(rate) * 10),
          let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))
    else { throw invalid }
    try file.read(into: buffer)
    guard buffer.frameLength == file.length, let samples = buffer.floatChannelData?[0] else {
      throw invalid
    }
    return (Array(UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength))), rate)
  }

  static func withCTC<T: Sendable>(_ path: URL, admission: ConcurrencyLimiter,
                                   _ body: @Sendable (CTCModel) async throws -> T) async throws -> T {
    let folder = try Stage.assembleBundled("nemo/ctc", files: [(path, "model.onnx")])
    defer { try? FileManager.default.removeItem(at: folder) }
    return try await withPreparedCTC(folder, entry: nil, limit: 30_000_000, admission: admission, body)
  }

  static func withPreparedCTC<T: Sendable>(_ path: URL, entry: String?, limit: Int, admission: ConcurrencyLimiter,
                                           _ body: @Sendable (CTCModel) async throws -> T) async throws -> T {
    return try await Model.withInspected(path, maxLoadBytes: limit, admission: admission) { model in
      return try await body(model.prepareCTC(entry: entry))
    }
  }

  static func transcribe(_ file: URL, source: CTCSource, admission: ConcurrencyLimiter) async throws -> Transcript {
    let start = ContinuousClock.now
    let clip = try recording(file)
    let frames = clip.samples.count * source.rate
    try source.check((frames + Int(clip.rate) / 2) / Int(clip.rate))
    let pcm: [Float]
    if clip.rate == source.rate {
      pcm = clip.samples
    } else {
      let blocks = SpeechStream.Blocks { writer in
        for start in stride(from: 0, to: clip.samples.count, by: 16000) {
          writer.yield(Array(clip.samples[start..<min(start + 16000, clip.samples.count)]))
        }
        writer.finish()
      }
      var converted: [Float] = []
      for try await block in try ResampledPCM(blocks, from: clip.rate, to: UInt32(source.rate)) {
        converted += block
      }
      pcm = converted
    }
    let samples = Tensor(pcm, shape: [1, Int64(pcm.count)])
    let path = try await source.open()
    let ready = ContinuousClock.now
    try Task.checkCancellation()
    let (text, prepared, recognized) = try await source.withRecognizer(path, admission: admission) { recognizer in
      let prepared = ContinuousClock.now
      try Task.checkCancellation()
      let text = try await recognizer.transcribe(samples, sampleRate: source.rate)
      return (text, prepared, ContinuousClock.now)
    }
    try Task.checkCancellation()
    return Transcript(text: text, timing: SpeechTiming(
      frames: samples.shape[1], input: ready - start, preparation: prepared - ready,
      recognition: recognized - prepared, cleanup: ContinuousClock.now - recognized, rate: source.rate))
  }
}

enum SpeechControl {
  case preparing
  case active(String, @Sendable () -> Void, captions: String = "", timing: String = "")
  case finishing
}

struct SpeechLab: View {
  let source: CTCSource
  let admission: ConcurrencyLimiter
  let openTicket: ((String) -> Void)?
  let openStory: ((String) -> Void)?
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Binding var control: SpeechControl?
  @State private var draft: String?
  @State private var failure: String?
  @State private var finalSamples = 0
  @State private var drafts = 0
  @State private var picker = false
  @State private var transcript: Transcript?
  @Environment(\.scenePhase) private var phase

  var body: some View {
    Section(source.isCatalog ? "English transcription · CPU" : "Speech recognition") {
      Text("Mono 8–96 kHz PCM16 WAV · \(source.rate) Hz model · \((source.rate + 9) / 10)–" + String(source.maxSamples) + " samples. Recordings stay on this device.").font(.footnote)
      Button("Transcribe sample") { predict(nil) }
      Button("Choose WAV") { picker = true }
        .fileImporter(isPresented: $picker, allowedContentTypes: [.wav]) { file in predict(file) }
      Text("Each draft reprocesses the whole utterance. Recording stops at " + String(format: "%.3g", Double(source.maxSamples) / Double(source.rate)) + " seconds.").font(.footnote)
      if control == nil {
        Button("Stream sample") { stream(sample: true) }
        Button("Start microphone") { stream(sample: false) }
      }
      if let failure { Text(failure).foregroundStyle(.red).accessibilityIdentifier("speechError") }
      if let draft { Text(draft).accessibilityIdentifier("speechDraft") }
      if let transcript {
        Text(transcript.text.isEmpty ? "No speech detected" : transcript.text).textSelection(.enabled)
          .accessibilityIdentifier("transcript")
        if !transcript.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
          if let openTicket {
            Button("Use transcript as ticket") { openTicket(transcript.text) }
          }
          if let openStory {
            Button("Use transcript in story") { openStory(transcript.text) }
          }
          KeepText(text: transcript.text)
        }
        if let timing = transcript.timing {
          Text(timing.summary).monospacedDigit().accessibilityIdentifier("speechTiming")
          Text("Includes model loading. RTF below 1 means processing took less time than the audio duration.")
            .font(.footnote)
        } else {
          Text(verbatim: "Final · \(finalSamples * 1000 / source.rate) ms · Drafts \(drafts)")
            .accessibilityIdentifier("speechFinal")
        }
      }
      DisclosureGroup("Credits") {
        Text((try? String(contentsOf: Speech.resource("Speech-Credits.txt"), encoding: .utf8)) ?? "")
          .font(.footnote).textSelection(.enabled)
      }
    }
    .onChange(of: phase) { if $0 == .background { transcript = nil } }
  }

  private func stream(sample: Bool) {
    start {
      transcript = nil
      failure = nil
      drafts = 0
      defer { control = nil; draft = nil }
      do {
        if !sample {
          try await SpeechStream.authorize()
          while phase == .inactive { try await Task.sleep(for: .milliseconds(50)) }
        }
        try Task.checkCancellation()
        guard phase == .active else { return }
        control = .preparing
        try await SpeechStream.run(sample: sample, source: source, admission: admission) { finish in
          guard !Task.isCancelled else { return }
          control = .active("Finish utterance", finish)
          draft = sample ? "Streaming sample…" : "Listening…"
        } update: { text, samples, final in
          guard !Task.isCancelled else { return }
          if final {
            draft = nil
            finalSamples = samples
            transcript = Transcript(text: text, timing: nil)
          } else {
            drafts += 1
            draft = "Draft · \(samples / source.rate) s · \(text)"
          }
        }
      } catch {
        if !Task.isCancelled { failure = error.localizedDescription }
      }
    }
  }

  private func predict(_ selection: Result<URL, Error>?) {
    failure = nil
    transcript = nil
    start {
      let url = try selection?.get() ?? Speech.resource("brother.wav")
      let result = try await Speech.transcribe(url, source: source, admission: admission)
      try Task.checkCancellation()
      transcript = result
    }
  }
}

struct PackageSpeech: View {
  // Keep both a duration limit and the original PCM allocation ceiling.
  nonisolated static func supports(_ capability: SpeechCapability) -> Bool {
    (8000...192000).contains(capability.sampleRate)
      && (1...min(960000, 60 * Int(capability.sampleRate))).contains(capability.windowSamples)
  }

  let name: String?
  let capability: SpeechCapability
  @State private var language: String?
  @State private var mode: String?
  @State private var timing = false
  let open: () async throws -> URL
  let admission: ConcurrencyLimiter
  let limit: Int
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Binding var control: SpeechControl?
  @Environment(\.scenePhase) private var phase
  @State private var captions: String?
  @State private var picker = false

  var body: some View {
    DisclosureGroup("Package transcription · " + (name ?? "Default")) {
      Text("Mono PCM16 WAV · 8–96 kHz · 0.1–10 seconds. Each line covers one model window and may overlap.").font(.footnote)
      Text("Model · \(capability.sampleRate) Hz · \(capability.windowSamples) samples per window").font(.caption)
      if !capability.languages.isEmpty {
        Picker("Language", selection: $language) {
          Text("Package default").tag(String?.none)
          ForEach(capability.languages, id: \.self) { Text($0).tag(Optional($0)) }
        }
      }
      if !capability.modes.isEmpty {
        Picker("Mode", selection: $mode) {
          Text("Default · " + capability.defaultMode).tag(String?.none)
          ForEach(capability.modes, id: \.self) { Text($0).tag(Optional($0)) }
        }
      }
      Toggle("Request timestamps", isOn: $timing)
      Button("Transcribe bundled WAV") { run(nil) }
      Button("Choose WAV") { picker = true }
        .fileImporter(isPresented: $picker, allowedContentTypes: [.wav]) { run($0) }
      Text("Microphone · first result after \(Double(capability.windowSamples) / Double(capability.sampleRate), specifier: "%.1f") s of audio or when you finish. Only recent captions are kept.")
        .font(.footnote)
      Button("Start package microphone") { listen() }
      if let captions { Text(captions).textSelection(.enabled) }
    }
    .onChange(of: phase) { if $0 == .background { captions = nil } }
  }

  private func listen() {
    start {
      captions = nil
      try await SpeechStream.authorize()
      while phase == .inactive { try await Task.sleep(for: .milliseconds(50)) }
      try Task.checkCancellation()
      guard phase == .active else { return }
      control = .preparing
      defer { control = nil }
      let path = try await open()
      try await Self.stream(path, entry: name, admission: admission, limit: limit, language: language, mode: mode,
                            timing: timing, sample: nil) { finish in
        guard !Task.isCancelled && phase == .active else { finish(); return }
        control = .active("Finish captions", finish, captions: "Listening…")
      } update: { text in
        guard !Task.isCancelled && phase == .active else { return }
        captions = text
        if case .active(let label, let finish, _, _) = control {
          control = .active(label, finish, captions: String(text.suffix(240)))
        }
      }
    }
  }

  private func run(_ file: Result<URL, Error>?) {
    start {
      captions = nil
      let audio = try file?.get() ?? Speech.resource("brother.wav")
      let result = try await Self.transcribe(open(), entry: name, audio: audio, admission: admission, limit: limit,
                                             language: language, mode: mode, timing: timing)
      try Task.checkCancellation()
      if phase != .background { captions = result }
    }
  }

  static func transcribe(_ path: URL, entry: String? = nil, audio: URL, admission: ConcurrencyLimiter, limit: Int,
                         language: String? = nil, mode: String? = nil, timing: Bool = false) async throws -> String {
    let (pcm, rate) = try Speech.recording(audio)
    // One second per send stays under the SDK input queue byte limit.
    let packets = SpeechStream.Blocks { sink in
      for start in stride(from: 0, to: pcm.count, by: Int(rate)) {
        sink.yield(Array(pcm[start..<min(start + Int(rate), pcm.count)]))
      }
      sink.finish()
    }
    return try await withRecognizer(path, entry: entry, admission: admission, limit: limit) { speech, capability in
      let text = try await recognize(speech, capability, packets, rate: rate, language: language,
                                     mode: mode, timing: timing, update: nil)
      return text.isEmpty ? "No speech detected" : text
    }
  }

  typealias Publish = @MainActor @Sendable (String) -> Void

  nonisolated static func stream(_ path: URL, entry: String? = nil, admission: ConcurrencyLimiter, limit: Int, language: String?,
                                 mode: String?, timing: Bool, sample: [Float]?, ready: SpeechStream.Ready,
                                 update: @escaping Publish) async throws {
    try await withRecognizer(path, entry: entry, admission: admission, limit: limit) { speech, capability in
      try await SpeechStream.input(sample, ready: ready) { packets, rate in
        let text = try await recognize(speech, capability, packets, rate: UInt32(rate), language: language,
                                       mode: mode, timing: timing, update: update)
        if text.isEmpty { await update("No speech detected") }
      }
    }
  }

  nonisolated private static func withRecognizer<T: Sendable>(
    _ path: URL, entry: String?, admission: ConcurrencyLimiter, limit: Int,
    run: @Sendable (SpeechModel, SpeechCapability) async throws -> T
  ) async throws -> T {
    return try await Model.withInspected(path, maxLoadBytes: limit, admission: admission) { model in
      let profile = model.speechCapability(entry: entry)
      guard let capability = profile, supports(capability) else {
        throw LabError("Missing speech entry or unsupported rate or window. Inspect the package again.")
      }
      return try await run(model.prepareSpeech(entry: entry), capability)
    }
  }

  nonisolated static func recognize(
    _ speech: SpeechModel, _ capability: SpeechCapability, _ packets: SpeechStream.Blocks,
    rate: UInt32, language: String?, mode: String?, timing: Bool, update: Publish?
  ) async throws -> String {
    var options = capability.options(inputSampleRate: rate)
    options.language = language
    options.mode = mode
    options.timing = timing
    return try await speech.withCaptions(packets, options: options) { captions in
      var transcript = ""
      for try await caption in captions {
        var lines = [String]()
        lines.append(caption.transcript + (caption.stop == .length ? " [length limit]" : ""))
        if timing {
          for unit in caption.units ?? [] {
            let rate = Double(caption.sampleRate)
            let interval = String(format: "%.3f–%.3f s", locale: Locale(identifier: "en_US_POSIX"),
                                  Double(unit.samples.lowerBound) / rate, Double(unit.samples.upperBound) / rate)
            lines.append("[\(interval)] \(unit.text)")
          }
        }
        let line = lines.filter { !$0.isEmpty }.joined(separator: "\n")
        guard !line.isEmpty else { continue }
        if !transcript.isEmpty { transcript += "\n" }
        transcript += line
        if let update {
          transcript = String(transcript.suffix(4096))
          await update(transcript)
        }
      }
      return transcript
    }
  }
}
