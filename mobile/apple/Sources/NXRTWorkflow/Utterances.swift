import CNXRT
import Foundation
import NXRT

/// An inspected endpointing policy and the paired speech interface it targets.
public struct UtteranceCapability: Decodable, Sendable {
  public let recognizer: String
  public var sampleRate: UInt32 { segments.sample_rate }
  public var maximumSamples: Int { segments.maximum_samples }
  private let segments: Segments

  private struct Segments: Codable, Sendable {
    let version: Int
    let sample_rate: UInt32
    let frame_samples, silence_samples, keep_silence_samples, minimum_samples, maximum_samples: Int
    let silence_mean_square: Float
    let draft_samples: [Int]
  }

  public func open(sampleRate: UInt32, maxSamples: Int) throws -> Utterances {
    try Utterances(policy: JSONEncoder().encode(segments), sampleRate: sampleRate, maxSamples: maxSamples)
  }
}

extension Model {
  /// Resolve the recognizer from this inspection before consuming the model.
  public func prepareUtterances(entry: String, sampleRate: UInt32, maxSamples: Int) async throws -> (SpeechModel, Utterances) {
    guard let binding = descriptors.first(where: { $0.entry == entry && $0.utterances != nil })?.utterances else {
      throw NXRTError("Utterance interface \(entry) is unavailable. Inspect the package and choose a supported entry.")
    }
    guard let profile = descriptors.first(where: { $0.entry == binding.recognizer && $0.speech != nil })?.speech else {
      throw NXRTError("Inspect the package and enable the speech recognizer for \(entry).")
    }
    guard profile.windowSamples <= maxSamples else {
      throw NXRTError("Speech window requires \(profile.windowSamples) samples. Raise maxSamples or choose a shorter window.")
    }
    let segmenter = try binding.open(sampleRate: sampleRate, maxSamples: maxSamples)
    return (try await prepareSpeech(entry: binding.recognizer), segmenter)
  }
}

/// Feed contiguous mono samples in order. Drafts replace earlier audio
/// with the same start. The exclusive end includes any trimmed silence.
public final class Utterances {
  public struct Event: Sendable {
    public let audio: [Float]
    public let start, endExclusive: UInt64
    public let final: Bool
    public let sampleRate: UInt32
    fileprivate let maxSamples: Int
  }

  private let handle: OpaquePointer
  public let packetLimit: Int
  public let sampleRate: UInt32
  private let maxSamples: Int

  /// Accept a standalone policy or the workflow metadata with a paired recognizer.
  public init(policy: Data, sampleRate: UInt32, maxSamples: Int) throws {
    guard maxSamples > 0 else { throw NXRTError("Choose a positive utterance sample limit.") }
    var result: OpaquePointer?
    var limit = 0
    try policy.withUnsafeBytes { buffer in
      try check(nxrt_create_utterances(buffer.bindMemory(to: UInt8.self).baseAddress, buffer.count,
                                       sampleRate, maxSamples, &limit, &result), "Opening utterance stream")
    }
    guard let result else { throw NXRTError("Missing utterance stream. Check the policy.") }
    self.sampleRate = sampleRate
    self.maxSamples = maxSamples
    handle = result
    packetLimit = limit
  }

  public func push(_ samples: [Float]) throws -> Event? {
    guard !samples.isEmpty else { throw NXRTError("Supply PCM samples or call finish.") }
    return try read(samples)
  }

  /// Split an arbitrary capture block and await each draft or final before advancing.
  public func consume(_ samples: [Float], emit: (Event) async throws -> Void) async throws {
    for i in stride(from: 0, to: samples.count, by: packetLimit) {
      try Task.checkCancellation()
      let end = i + min(packetLimit, samples.count - i)
      if let event = try push(Array(samples[i..<end])) { try await emit(event) }
    }
  }

  /// The source span includes trimmed silence. A final replaces drafts at the same start.
  public struct Caption: Sendable {
    public let start, endExclusive: UInt64
    public let final: Bool
    public let window: CaptionWindow
    public let elapsed: Duration
  }

  /// Consume one ordered PCM stream. Await each callback before reading ahead.
  /// Flush only after normal EOF. Discard the segmenter after cancellation or failure.
  public func transcribe<Source: AsyncSequence & Sendable>(
    _ source: Source, with speech: SpeechModel, language: String? = nil, mode: String? = nil,
    emit: sending @isolated(any) (Caption) async throws -> Void
  ) async throws where Source.Element == [Float] {
    func decode(_ event: Event) async throws {
      try Task.checkCancellation()
      let start = ContinuousClock.now
      let window = try await speech.caption(event, language: language, mode: mode)
      try Task.checkCancellation()
      try await emit(Caption(start: event.start, endExclusive: event.endExclusive, final: event.final,
                             window: window, elapsed: start.duration(to: .now)))
    }
    try Task.checkCancellation()
    for try await block in source {
      try Task.checkCancellation()
      try await consume(block, emit: decode)
    }
    try Task.checkCancellation()
    if let tail = try finish() { try await decode(tail) }
  }

  public func finish() throws -> Event? { try read([]) }

  private func read(_ samples: [Float]) throws -> Event? {
    defer { withExtendedLifetime(self) {} }
    var event = NxrtUtterance()
    try check(nxrt_push_utterances(handle, samples, samples.count, &event), "Segmenting audio")
    guard let data = event.samples else { return nil }
    let audio = Array(UnsafeBufferPointer(start: data, count: event.count))
    return Event(audio: audio, start: event.start, endExclusive: event.end, final: event.is_final != 0,
                 sampleRate: sampleRate, maxSamples: maxSamples)
  }

  deinit { nxrt_release_utterances(handle) }
}

extension SpeechModel {
  /// Re-decode a growing clip on its source clock. Only finals request alignment.
  public func caption(_ event: Utterances.Event, language: String? = nil,
                      mode: String? = nil) async throws -> CaptionWindow {
    let source = AsyncStream<[Float]> { stream in
      stream.yield(event.audio)
      stream.finish()
    }
    var options = Options(sampleRate: event.sampleRate, maxWindowSamples: event.maxSamples)
    options.language = language
    options.mode = mode
    options.origin = event.start
    options.timing = event.final
    options.queueItems = 1
    options.inputBytes = event.audio.count * MemoryLayout<Float>.stride
    return try await withCaptions(source, options: options) { windows in
      var reader = windows.makeAsyncIterator()
      guard let window = try await reader.next(), try await reader.next() == nil else {
        throw NXRTError("Expected one caption per utterance. Check the recognizer window and segment limits.")
      }
      return window
    }
  }
}
