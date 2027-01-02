import PlaygroundKit
import AVFoundation
import NXRT
import NXRTWorkflow
import NXRTModelSource
import NXRTHub
import SwiftUI

private let sampleText = "Welcome to the playground."

struct Synthesis: Sendable {
  let model: HubArtifact
  let vocab: HubArtifact

  private func withVoice<T: Sendable>(_ root: URL, _ admission: ConcurrencyLimiter,
      _ body: @Sendable (Model, Model.Descriptor) async throws -> T) async throws -> T {
    try Task.checkCancellation()
    return try await Stage.withModel("mms", model.open(in: root), maxLoadBytes: 128_000_000,
                                     admission: admission, sidecar: (vocab.open(in: root), "vocab.json")) { owner in
      let voices = owner.descriptors.filter { $0.synthesis != nil }
      guard voices.count == 1, let voice = voices.first else {
        throw LabError("Expected one speech synthesis interface in the example.")
      }
      return try await body(owner, voice)
    }
  }

  func inspect(root: URL, admission: ConcurrencyLimiter) async throws -> Model.Descriptor {
    try await ModelStore.shared.withLease(root) {
      try await withVoice(root, admission) { _, voice in voice }
    }
  }

  func render(root: URL, admission: ConcurrencyLimiter, text: String) async throws -> SpeechClip {
    try await withVoice(root, admission) { owner, voice in
      try await SpeechClip.synthesize(text, owner: owner, entry: voice.entry)
    }
  }
}

struct ExampleVoiceLab: View {
  let voice: Synthesis
  let root: URL
  let admission: ConcurrencyLimiter
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @State private var descriptor: Model.Descriptor?
  @State private var failure: String?
  @State private var attempt = 0

  var body: some View {
    Group {
      if let capability = descriptor?.synthesis {
        SynthesisLab(capability: capability, initial: sampleText, render: { text in
          try await voice.render(root: root, admission: admission, text: text)
        }, start: start)
      } else if let failure {
        Text(failure)
        Button("Retry voice inspection") { attempt += 1 }
      } else {
        ProgressView("Checking voice…")
      }
    }.task(id: attempt) {
      failure = nil
      do { descriptor = try await voice.inspect(root: root, admission: admission) }
      catch { if !Task.isCancelled { failure = error.localizedDescription } }
    }
  }
}

struct SpeechClip: Sendable {
  static func synthesize(_ text: String, owner: Model, entry: String?) async throws -> SpeechClip {
    try Task.checkCancellation()
    let audio = try await owner.prepareSynthesis(entry: entry).synthesize(text)
    try Task.checkCancellation()
    return try SpeechClip(audio.samples, rate: audio.sampleRate)
  }

  let samples: [Int16]

  let rate: Int

  init(_ output: Tensor, rate: Int) throws {
    self.rate = rate
    guard (8000...192000).contains(rate), let values = try? output.floats(),
          output.shape == [1, Int64(values.count)], values.allSatisfy(\.isFinite) else {
      throw LabError("Expected finite mono audio at 8–192 kHz. Check the voice package.")
    }
    guard values.count <= rate * 30 else { throw LabError("Speech exceeds 30 seconds. Try a shorter sentence.") }
    guard values.contains(where: { abs($0) > 0.001 }) else {
      throw LabError("The voice returned silent audio. Try synthesizing again or change the text.")
    }
    samples = values.map { Int16(max(-1, min(1, $0)) * 32767) }
  }

  var milliseconds: Int { samples.count * 1000 / rate }

  // AVAudioPlayer needs a container. Keep the entire mono PCM16 WAV in memory.
  var wav: Data {
    let bytes = UInt32(samples.count * 2)
    var data = Data("RIFF".utf8)
    func append<T: FixedWidthInteger>(_ value: T) {
      withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
    }
    append(36 + bytes)
    data.append(contentsOf: "WAVEfmt ".utf8)
    append(UInt32(16))
    append(UInt16(1))
    append(UInt16(1))
    append(UInt32(rate))
    append(UInt32(rate * 2))
    append(UInt16(2))
    append(UInt16(16))
    data.append(contentsOf: "data".utf8)
    append(bytes)
    samples.withUnsafeBytes { data.append(contentsOf: $0) }
    return data
  }

  @MainActor func play(volume: Float = 1) async throws {
    try PlaygroundAudio.acquire()
    defer { PlaygroundAudio.release() }
    let session = AVAudioSession.sharedInstance()
    let previous = (session.category, session.mode, session.categoryOptions)
    try session.setCategory(.playback, mode: .spokenAudio)
    defer {
      try? session.setActive(false, options: .notifyOthersOnDeactivation)
      try? session.setCategory(previous.0, mode: previous.1, options: previous.2)
    }
    try session.setActive(true)
    let player = try AVAudioPlayer(data: wav)
    player.volume = volume
    defer { player.stop() }
    try Task.checkCancellation()
    guard player.play() else { throw LabError("Could not play speech. Check the output device and retry.") }
    while player.isPlaying { try await Task.sleep(for: .milliseconds(40)) }
  }
}

struct SynthesisLab: View {
  let capability: Model.Descriptor.SynthesisCapability
  var initial = ""
  let render: (String) async throws -> SpeechClip
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Environment(\.scenePhase) private var phase
  @State private var text = ""
  @State private var clip: SpeechClip?
  @State private var playback: Task<Void, Never>?
  @State private var message: String?

  private func stop() { playback?.cancel() }

  nonisolated static func synthesize(_ text: String, path: URL, entry: String?, limit: Int,
                                     admission: ConcurrencyLimiter) async throws -> SpeechClip {
    return try await Model.withInspected(path, maxLoadBytes: limit, admission: admission) { owner in
      try await SpeechClip.synthesize(text, owner: owner, entry: entry)
    }
  }

  var body: some View {
    Section("Text to speech") {
      TextField("Text to speak", text: $text)
        .accessibilityIdentifier("synthesisInput")
      InsertText(field: "speech input", value: $text)
      Text("\(text.utf8.count) / \(String(capability.maxUTF8Bytes)) UTF-8 bytes · \(String(capability.sampleRate)) Hz")
        .font(.footnote).accessibilityIdentifier("synthesisLimit")
      DisclosureGroup("Supported characters") {
        Text(verbatim: capability.alphabet)
        Text("Separators · " + capability.separators.debugDescription)
        if capability.lowercaseASCII { Text("ASCII letters are converted to lowercase.") }
      }
      Button("Synthesize speech") {
        let input = text
        start {
          message = nil
          clip = nil
          let speech = try await render(input)
          try Task.checkCancellation()
          if phase != .background && input == text { clip = speech }
        }
      }.disabled(playback != nil || text.isEmpty || UInt64(text.utf8.count) > capability.maxUTF8Bytes)
      if let clip {
        let clock = clip.rate % 1000 == 0 ? "\(clip.rate / 1000) kHz" : "\(clip.rate) Hz"
        Text("Speech ready · \(String(clip.milliseconds)) ms · \(clock) mono").accessibilityIdentifier("speechReady")
        if playback != nil {
          Button("Stop playback") { stop() }
        } else {
          Button("Play speech") {
            message = nil
            playback = Task {
              defer { playback = nil }
              do { try await clip.play() }
              catch is CancellationError {}
              catch { message = error.localizedDescription }
            }
          }
        }
      }
      if let message { Text(message) }
    }
    .onAppear { if text.isEmpty { text = initial } }
    .onChange(of: text) { _ in stop(); clip = nil; message = nil }
    .onChange(of: phase) {
      if $0 != .active { stop() }
      if $0 == .background { text = initial; clip = nil }
    }
    .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification)) {
      if ($0.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt) == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue { stop() }
    }
    .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in stop() }
    .onDisappear { stop() }
  }
}
