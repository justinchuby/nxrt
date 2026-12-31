import CNXRT
import Foundation
import NXRT

public struct SpeechCapability: Sendable, Decodable {
  public let sampleRate: UInt32
  public let windowSamples: Int
  public let overlapSamples: Int
  public let languages: [String]
  public let modes: [String]
  public let defaultMode: String

  private enum CodingKeys: String, CodingKey {
    case sampleRate = "sample_rate"
    case windowSamples = "window_samples"
    case overlapSamples = "overlap_samples"
    case languages, modes
    case defaultMode = "default_mode"
  }
}

public struct SpeechMetrics: Sendable {
  public struct Queue: Sendable {
    public let peakItems, peakBytes: Int
    public let accepted, blockedAttempts: UInt64
  }
  public let input, output: Queue
  public let firstPublicationNs, cancellationToOutcomeNs: Int64?

  fileprivate init(_ m: NxrtSpeechMetrics) {
    input = Queue(peakItems: m.input_peak_items, peakBytes: m.input_peak_bytes,
                  accepted: m.input_accepted, blockedAttempts: m.input_blocked)
    output = Queue(peakItems: m.output_peak_items, peakBytes: m.output_peak_bytes,
                   accepted: m.output_accepted, blockedAttempts: m.output_blocked)
    firstPublicationNs = m.first_publication_ns < 0 ? nil : m.first_publication_ns
    cancellationToOutcomeNs = m.cancellation_to_outcome_ns < 0 ? nil : m.cancellation_to_outcome_ns
  }
}

public struct CaptionWindow: Sendable, Equatable {
  public struct Unit: Sendable, Equatable {
    public let text: String
    public let samples: Range<UInt64>
  }
  public enum Stop: Int32, Sendable { case end = 1, noSpeech, length }
  public let transcript: String
  public let context: Range<UInt64>
  public let coverage: Range<UInt64>
  public let sampleRate: UInt32
  public let stop: Stop
  public let units: [Unit]?

  fileprivate init(_ caption: OpaquePointer) throws {
    var info = NxrtCaptionInfo()
    try check(nxrt_caption_info(caption, &info), "Reading caption")
    guard let reason = Stop(rawValue: info.stop) else { throw NXRTError("Unknown speech stop code.") }
    stop = reason
    transcript = String(decoding: UnsafeBufferPointer(start: info.text, count: info.text_len), as: UTF8.self)
    context = info.context_start..<info.end
    coverage = info.coverage_start..<info.end
    sampleRate = info.sample_rate
    units = info.has_timing == 0 ? nil : try (0..<info.units).map { index in
      var start: UInt64 = 0, end: UInt64 = 0, size = 0
      var bytes: UnsafePointer<UInt8>?
      try check(nxrt_caption_unit(caption, index, &start, &end, &bytes, &size), "Reading aligned unit")
      return Unit(text: String(decoding: UnsafeBufferPointer(start: bytes, count: size), as: UTF8.self),
                  samples: start..<end)
    }
  }
}

extension Model {
  public func prepareSpeech() async throws -> SpeechModel {
    try await worker.perform { try check(nxrt_prepare_speech($0), "Preparing speech") }
    return SpeechModel(model: self)
  }
}

public struct SpeechModel: Sendable {
  fileprivate let model: Model
  public struct Options: Sendable {
    public var sampleRate: UInt32
    public var origin: UInt64 = 0
    public var language: String?
    public var mode: String?
    public var timing = false
    public var resample = false
    public var maxWindowSamples: Int
    public var queueItems = 2
    public var inputBytes = 1024 * 1024
    public var outputBytes = 1024 * 1024

    public init(sampleRate: UInt32, maxWindowSamples: Int) {
      self.sampleRate = sampleRate
      self.maxWindowSamples = maxWindowSamples
    }
  }

  /// One scoped reader. Feed contiguous mono PCM at the declared rate.
  /// Each transcript includes the full window context, possibly overlapping.
  public func withCaptions<Source: AsyncSequence & Sendable, T: Sendable>(
    _ source: Source, options: Options,
    onMetrics: (@Sendable (SpeechMetrics) -> Void)? = nil,
    _ body: @Sendable @escaping (Captions) async throws -> T
  ) async throws -> T where Source.Element == [Float] {
    let run = try await model.worker.perform { try CaptionRun($0, options) }
    defer {
      if let onMetrics, let metrics = try? run.metrics() { onMetrics(metrics) }
    }
    return try await withTaskCancellationHandler {
      do {
        let result = try await withThrowingTaskGroup(of: T?.self, returning: T.self) { group in
          group.addTask {
            do {
              var offset = options.origin
              for try await samples in source {
                try Task.checkCancellation()
                let (end, overflow) = offset.addingReportingOverflow(UInt64(samples.count))
                guard !overflow else { throw NXRTError("PCM sample position overflow.") }
                let start = offset
                let accepted = try await blocking { try run.send(samples, at: start) }
                if !accepted { return nil }
                offset = end
              }
              try run.finish()
              return nil
            } catch {
              run.cancel()
              throw error
            }
          }
          group.addTask {
            defer { run.cancel() }
            return .some(try await body(Captions(run: run)))
          }
          defer { group.cancelAll() }
          while let completed = try await group.next() {
            if let result = completed { return result }
          }
          throw CancellationError()
        }
        await run.shutdown()
        try Task.checkCancellation()
        return result
      } catch {
        await run.shutdown()
        throw error
      }
    } onCancel: { run.cancel() }
  }
}

public struct Captions: AsyncSequence, Sendable {
  public typealias Element = CaptionWindow
  fileprivate let run: CaptionRun
  public struct AsyncIterator: AsyncIteratorProtocol {
    fileprivate let run: CaptionRun
    public mutating func next() async throws -> CaptionWindow? {
      try Task.checkCancellation()
      let current = run
      return try await blocking { try current.next() }
    }
  }
  public func makeAsyncIterator() -> AsyncIterator { AsyncIterator(run: run) }
}

// Never park Swift's cooperative executor in a native readiness wait.
private func blocking<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
  try await withCheckedThrowingContinuation { reply in
    DispatchQueue.global(qos: .userInitiated).async { reply.resume(with: Result(catching: work)) }
  }
}

private final class CaptionRun: @unchecked Sendable {
  private let run: OpaquePointer
  private let producer: OpaquePointer
  private let consumer: OpaquePointer
  private let readLock = NSLock()
  private var closed = false

  init(_ model: OpaquePointer, _ options: SpeechModel.Options) throws {
    guard options.queueItems > 0, options.maxWindowSamples > 0, options.inputBytes > 0,
          options.outputBytes > 0, options.language?.utf8.contains(0) != true,
          options.mode?.utf8.contains(0) != true else {
      throw NXRTError("Choose positive speech limits and remove NUL from language and mode.")
    }
    var handle: OpaquePointer?, sender: OpaquePointer?, reader: OpaquePointer?
    func start(_ language: UnsafePointer<CChar>?, _ mode: UnsafePointer<CChar>?) throws {
      var config = NxrtSpeechOptions(origin: options.origin, sample_rate: options.sampleRate,
        language: language, mode: mode, timing: options.timing ? 1 : 0, resample: options.resample ? 1 : 0,
        max_window_samples: options.maxWindowSamples, input_items: options.queueItems,
        input_bytes: options.inputBytes, output_items: options.queueItems, output_bytes: options.outputBytes)
      try check(nxrt_start_speech(model, &config, &handle), "Starting speech")
    }
    try (options.language ?? "").withCString { lang in
      try (options.mode ?? "").withCString { mode in
        try start(options.language == nil ? nil : lang, options.mode == nil ? nil : mode)
      }
    }
    do {
      try check(nxrt_speech_waiter(handle, &sender), "Creating PCM waiter")
      try check(nxrt_speech_waiter(handle, &reader), "Creating caption waiter")
      guard let handle, let sender, let reader else { throw NXRTError("Missing speech run endpoints.") }
      run = handle
      producer = sender
      consumer = reader
    } catch {
      nxrt_release_speech_waiter(sender)
      nxrt_release_speech_waiter(reader)
      nxrt_release_speech_run(handle)
      throw error
    }
  }

  func send(_ samples: [Float], at offset: UInt64) throws -> Bool {
    while true {
      var status: Int32 = 0
      try check(nxrt_speech_send(run, offset, samples, samples.count, &status), "Sending PCM")
      if status != 0 { return status == 1 }
      try check(nxrt_speech_wait(producer), "Waiting for input credit")
    }
  }

  func finish() throws { try check(nxrt_speech_finish(run), "Finishing PCM") }

  func next() throws -> CaptionWindow? {
    guard readLock.try() else { throw NXRTError("Use one caption reader at a time.") }
    defer { readLock.unlock() }
    if closed { return nil }
    while true {
      var status: Int32 = 0
      var event: OpaquePointer?
      try check(nxrt_speech_next(run, &event, &status), "Reading speech")
      if let event {
        defer { nxrt_release_caption(event) }
        return try CaptionWindow(event)
      }
      if status == 3 { throw CancellationError() }
      if status != 0 { return nil }
      try check(nxrt_speech_wait(consumer), "Waiting for captions")
    }
  }

  func metrics() throws -> SpeechMetrics {
    var value = NxrtSpeechMetrics()
    try check(nxrt_speech_metrics(consumer, &value), "Reading speech metrics")
    return SpeechMetrics(value)
  }

  func cancel() { nxrt_release_status(nxrt_speech_cancel(consumer)) }

  private func close() {
    cancel()
    readLock.withLock {
      if !closed {
        closed = true
        nxrt_release_speech_run(run)
      }
    }
  }

  func shutdown() async {
    await withCheckedContinuation { reply in
      DispatchQueue.global().async { self.close(); reply.resume() }
    }
  }

  deinit {
    close()
    nxrt_release_speech_waiter(consumer)
    nxrt_release_speech_waiter(producer)
  }
}
