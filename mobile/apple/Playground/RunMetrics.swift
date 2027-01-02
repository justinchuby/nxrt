import NXRT
import NXRTWorkflow
import Foundation
import Darwin

/// Process-wide footprint and RSS at an explicit checkpoint, outside native timing.
/// The high-water mark includes work before this comparison.
struct ProcessMemory: Encodable {
  let residentBytes: UInt64?
  let lifetimePeakResidentBytes: UInt64?
  var physicalFootprintBytes: UInt64? = nil

  // Resident pages can include reusable allocator regions and clean files.
  // Read the kernel charge separately and accept older task_info revisions.
  private static func footprint() -> UInt64? {
    var info = task_vm_info_data_t()
    let capacity = MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
    var count = mach_msg_type_number_t(capacity)
    let status = withUnsafeMutablePointer(to: &info) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    guard status == KERN_SUCCESS, let offset = MemoryLayout<task_vm_info_data_t>.offset(of: \.phys_footprint),
          Int(count) * MemoryLayout<integer_t>.size >= offset + MemoryLayout.size(ofValue: info.phys_footprint),
          info.phys_footprint > 0 else { return nil }
    return info.phys_footprint
  }

  static func read() -> Self {
    var info = mach_task_basic_info_data_t()
    let capacity = MemoryLayout<mach_task_basic_info_data_t>.size / MemoryLayout<integer_t>.size
    var count = mach_msg_type_number_t(capacity)
    let status = withUnsafeMutablePointer(to: &info) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
        task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
      }
    }
    guard status == KERN_SUCCESS, count == capacity else {
      return Self(residentBytes: nil, lifetimePeakResidentBytes: nil, physicalFootprintBytes: footprint())
    }
    return Self(residentBytes: info.resident_size > 0 ? info.resident_size : nil,
                lifetimePeakResidentBytes: info.resident_size_max > 0 ? info.resident_size_max : nil,
                physicalFootprintBytes: footprint())
  }
}

struct RunMemory: Encodable {
  let beforeLoad, afterLoad: ProcessMemory
  let afterRuns: [ProcessMemory]

  private func size(_ bytes: UInt64?) -> String { bytes.map { "\($0) B" } ?? "unavailable" }

  func activationSummary(_ bytes: Int64?, planning: Bool = true) -> String {
    let estimate = planning ? (bytes.map { "\($0) bytes" } ?? "unavailable for this run")
      : "unavailable for partitioned execution"
    return """
    Activation estimate · \(estimate)
    Excludes weights, persistent state and workspace. RSS covers the whole process.
    \(summary)
    """
  }

  func workflowSummary(afterClose: ProcessMemory) -> String {
    func checkpoints(_ key: KeyPath<ProcessMemory, UInt64?>) -> String {
      "before \(size(beforeLoad[keyPath: key])) · prepared \(size(afterLoad[keyPath: key]))"
        + " · returned \(size(afterRuns.last?[keyPath: key])) · closed \(size(afterClose[keyPath: key]))"
    }
    return """
    Process RSS · \(checkpoints(\.residentBytes))
    Physical footprint · \(checkpoints(\.physicalFootprintBytes))
    Process lifetime peak RSS · \(size(beforeLoad.lifetimePeakResidentBytes)) → \(size(afterClose.lifetimePeakResidentBytes))
    """
  }

  var loadSummary: String {
    """
    Physical footprint · before \(size(beforeLoad.physicalFootprintBytes)) · loaded \(size(afterLoad.physicalFootprintBytes))
    Process RSS · before \(size(beforeLoad.residentBytes)) · loaded \(size(afterLoad.residentBytes))
    """
  }

  var summary: String {
    let largest = afterRuns.compactMap(\.residentBytes).max()
    return """
    \(loadSummary)
    Largest post-run footprint · \(size(afterRuns.compactMap(\.physicalFootprintBytes).max()))
    Largest post-run RSS · \(size(largest))
    Process lifetime peak RSS · \(size(beforeLoad.lifetimePeakResidentBytes)) → \(size(afterRuns.last?.lifetimePeakResidentBytes))
    """
  }
}

/// Descriptive statistics over the entire observed series after the first invocation.
struct WarmLatency: Encodable {
  let count: Int
  let medianNanoseconds, populationStdDevNanoseconds: Double
  let p95Nanoseconds: Int64?

  init(samples: [Int64]) {
    let warm = samples.dropFirst().sorted()
    let n = warm.count
    precondition(n > 0)
    count = n
    medianNanoseconds = (Double(warm[(n - 1) / 2]) + Double(warm[n / 2])) / 2
    let mean = warm.reduce(0.0) { $0 + Double($1) } / Double(n)
    let sum = warm.reduce(0.0) { partial, ns in
      let delta = Double(ns) - mean
      return partial + delta * delta
    }
    populationStdDevNanoseconds = (sum / Double(n)).squareRoot()
    p95Nanoseconds = n >= 20 ? warm[(95 * n - 1) / 100] : nil
  }
}

/// Elapsed seconds from request start to each delivered token, including empty deltas.
/// The callers cap generation at 32 or 128 events. Never retain text or IDs here.
struct StreamTiming {
  private(set) var arrivals: [Double] = []
  private(set) var firstText: Double?
  private(set) var prefillRate: Double?
  private(set) var cacheSummary: String?
  private(set) var stopped = false

  static func consume(_ events: StreamEvents<TokenEvent>, started: ContinuousClock.Instant,
                      admission: ConcurrencyLimiter,
                      update: @MainActor @Sendable (String) -> Void) async throws -> Self {
    var timing = Self()
    for try await event in events {
      try Task.checkCancellation()
      guard try admission.snapshot().limit > 0 else {
        throw LabError("Generation paused. Return to the foreground and retry.")
      }
      if timing.arrivals.isEmpty, event.elapsed > .zero {
        timing.prefillRate = Double(event.consumed) / (event.elapsed / .seconds(1))
      }
      timing.cacheSummary = "Logical feedback · \(event.consumed) rows · \(event.feedbackBytes) B"
      timing.record(at: (ContinuousClock.now - started) / .seconds(1), hasText: event.changed)
      timing.stopped = event.stopped
      if event.changed, let text = event.text { await update(text) }
    }
    return timing
  }

  mutating func record(at seconds: Double, hasText: Bool) {
    arrivals.append(seconds)
    if hasText && firstText == nil { firstText = seconds }
  }

  var rate: Double? {
    guard let first = arrivals.first, let last = arrivals.last, last > first else { return nil }
    return Double(arrivals.count - 1) / (last - first)
  }

  var summary: String {
    func ms(_ value: Double?) -> String { value.map { String(format: "%.2f ms", $0 * 1000) } ?? "unavailable" }
    func speed(_ value: Double?) -> String { value.map { String(format: "%.1f tok/s", $0) } ?? "unavailable" }
    var lines = [
      "\(arrivals.count) token events · includes EOS if emitted",
      "TTFT \(ms(arrivals.first)) · first text \(ms(firstText))",
      "After first \(speed(rate))",
    ]
    if let prefillRate { lines.append("Prefill run \(speed(prefillRate))") }
    if let cacheSummary { lines.append(cacheSummary) }
    let gaps = zip(arrivals.dropFirst(), arrivals).map { $0 - $1 }.sorted()
    if !gaps.isEmpty {
      let median = (gaps[(gaps.count - 1) / 2] + gaps[gaps.count / 2]) / 2
      let tail = gaps.count >= 20 ? " · p95 \(ms(gaps[(95 * gaps.count - 1) / 100]))" : ""
      lines.append("Token gap median \(ms(median))\(tail)")
    }
    return lines.joined(separator: "\n")
  }
}

// A fixed-size, explicitly requested comparison. No URL, names, shapes or values.
struct HostConditions: Encodable, Equatable {
  let callLimit: UInt32
  let lowPower: Bool
  let thermal: String

  init(callLimit: UInt32, lowPower: Bool, thermal: String) {
    self.callLimit = callLimit
    self.lowPower = lowPower
    self.thermal = thermal
  }

  init(_ host: ConcurrencyLimiter) throws {
    callLimit = try host.snapshot().limit
    lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: thermal = "nominal"
    case .fair: thermal = "fair"
    case .serious: thermal = "serious"
    case .critical: thermal = "critical"
    @unknown default: thermal = "unavailable"
    }
  }

  /// Equal endpoints cannot rule out intermediate throttling.
  func assessment(against others: [Self]) -> String {
    if others.contains(where: { $0.callLimit != callLimit }) { return "grantChanged" }
    if others.contains(where: { $0.lowPower != lowPower }) { return "powerChanged" }
    if thermal == "unavailable" || others.contains(where: { $0.thermal == "unavailable" }) { return "incomplete" }
    return others.allSatisfy { $0.thermal == thermal } ? "matched" : "thermalChanged"
  }

  var summary: String { "\(thermal) · low power \(lowPower ? "on" : "off") · call limit \(callLimit)" }
}

/// Only the final invocation is compared. Neither names nor values enter the report.
struct CPUReference: Encodable {
  let before, after: HostConditions
  let samplesNanoseconds: [Int64]
  let warm: WarmLatency
  let loadNanoseconds: Int64
  let comparedBytes: Int
  let agrees: Bool

  var summary: String {
    let median = String(format: "%.3f", warm.medianNanoseconds / 1e6)
    return "CPU warm median \(median) ms · " +
      (agrees ? "Final outputs agree" : "Final outputs differ") + " · \(comparedBytes) B"
  }

  static func matches(_ candidate: Tensor, _ reference: Tensor) -> Bool {
    guard candidate.dataType == reference.dataType, candidate.shape == reference.shape,
          candidate.bytes.count == reference.bytes.count else { return false }
    guard reference.dataType == 1 else { return candidate.bytes == reference.bytes }
    guard reference.bytes.count.isMultiple(of: 4) else { return false }
    return candidate.bytes.withUnsafeBytes { actual in
      reference.bytes.withUnsafeBytes { expected in
        for index in stride(from: 0, to: expected.count, by: 4) {
          let a = Double(actual.loadUnaligned(fromByteOffset: index, as: Float.self))
          let b = Double(expected.loadUnaligned(fromByteOffset: index, as: Float.self))
          if !a.isFinite || !b.isFinite || abs(a - b) > 1e-5 + 1e-4 * abs(b) { return false }
        }
        return true
      }
    }
  }

  static func measure(path: URL, limit: Int, host: ConcurrencyLimiter, inputs: [String: Tensor],
                      names: [String], candidate: [String: Tensor], count: Int) async throws -> Self {
    let bytes = candidate.values.reduce(0) { $0 + $1.bytes.count }
    guard bytes <= 16 * 1024 * 1024 else {
      throw LabError("Comparison retains up to 16 MiB of outputs. Try a smaller input or measure one session.")
    }
    let before = try HostConditions(host)
    let cpu = try await Session.load(path, diagnostics: true, maxLoadBytes: limit,
                                     placement: .require(.cpu), admission: host)
    do {
      var samples: [Int64] = []
      var load: Int64 = 0
      var agrees = false
      for index in 0..<count {
        try Task.checkCancellation()
        let outputs = try await cpu.run(inputs, outputs: names)
        let stats = try await cpu.diagnostics()
        guard let ns = stats.lastRunNanoseconds, stats.device == "cpu", !stats.mixedPlacement, !stats.fallback else {
          throw LabError("Could not confirm a timed CPU-only reference. Check placement.")
        }
        samples.append(ns)
        load = stats.loadNanoseconds
        if index == count - 1 {
          agrees = !outputs.isEmpty && outputs.count == candidate.count && outputs.allSatisfy { name, tensor in
            guard let value = candidate[name] else { return false }
            return matches(value, tensor)
          }
        }
      }
      let after = try HostConditions(host)
      await cpu.close()
      try Task.checkCancellation()
      return Self(before: before, after: after, samplesNanoseconds: samples, warm: WarmLatency(samples: samples), loadNanoseconds: load,
                  comparedBytes: bytes, agrees: agrees)
    } catch {
      await cpu.close()
      throw error
    }
  }
}
