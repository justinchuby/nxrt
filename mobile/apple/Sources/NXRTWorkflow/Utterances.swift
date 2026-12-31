import CNXRT
import Foundation
import NXRT

/// Feed contiguous mono samples in order. Drafts replace earlier audio
/// with the same start. The exclusive end includes any trimmed silence.
public final class Utterances {
  public struct Event: Sendable {
    public let audio: [Float]
    public let start, endExclusive: UInt64
    public let final: Bool
  }

  private let handle: OpaquePointer
  public let packetLimit: Int

  public init(policy: Data, sampleRate: UInt32, maxSamples: Int) throws {
    guard maxSamples > 0 else { throw NXRTError("Choose a positive utterance sample limit.") }
    var result: OpaquePointer?
    var limit = 0
    try policy.withUnsafeBytes { buffer in
      try check(nxrt_create_utterances(buffer.bindMemory(to: UInt8.self).baseAddress, buffer.count,
                                       sampleRate, maxSamples, &limit, &result), "Opening utterance stream")
    }
    guard let result else { throw NXRTError("Missing utterance stream. Check the policy.") }
    handle = result
    packetLimit = limit
  }

  public func push(_ samples: [Float]) throws -> Event? {
    guard !samples.isEmpty else { throw NXRTError("Supply PCM samples or call finish.") }
    return try read(samples)
  }

  public func finish() throws -> Event? { try read([]) }

  private func read(_ samples: [Float]) throws -> Event? {
    defer { withExtendedLifetime(self) {} }
    var event = NxrtUtterance()
    try check(nxrt_push_utterances(handle, samples, samples.count, &event), "Segmenting audio")
    guard let data = event.samples else { return nil }
    let audio = Array(UnsafeBufferPointer(start: data, count: event.count))
    return Event(audio: audio, start: event.start, endExclusive: event.end, final: event.is_final != 0)
  }

  deinit { nxrt_release_utterances(handle) }
}
