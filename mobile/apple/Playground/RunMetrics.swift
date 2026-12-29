import Foundation
import Darwin

/// Process-wide RSS at an explicit checkpoint, outside native timing.
/// The high-water mark includes work before this comparison.
struct ProcessMemory: Encodable {
  let residentBytes: UInt64?
  let lifetimePeakResidentBytes: UInt64?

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
      return Self(residentBytes: nil, lifetimePeakResidentBytes: nil)
    }
    return Self(residentBytes: info.resident_size > 0 ? info.resident_size : nil,
                lifetimePeakResidentBytes: info.resident_size_max > 0 ? info.resident_size_max : nil)
  }
}

struct RunMemory: Encodable {
  let beforeLoad, afterLoad: ProcessMemory
  let afterRuns: [ProcessMemory]

  var summary: String {
    func size(_ bytes: UInt64?) -> String { bytes.map { "\($0) B" } ?? "unavailable" }
    let largest = afterRuns.compactMap(\.residentBytes).max()
    return """
    Process RSS · before \(size(beforeLoad.residentBytes)) · loaded \(size(afterLoad.residentBytes))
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
  var prefillRate: Double?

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
    let gaps = zip(arrivals.dropFirst(), arrivals).map { $0 - $1 }.sorted()
    if !gaps.isEmpty {
      let median = (gaps[(gaps.count - 1) / 2] + gaps[gaps.count / 2]) / 2
      let tail = gaps.count >= 20 ? " · p95 \(ms(gaps[(95 * gaps.count - 1) / 100]))" : ""
      lines.append("Token gap median \(ms(median))\(tail)")
    }
    return lines.joined(separator: "\n")
  }
}
