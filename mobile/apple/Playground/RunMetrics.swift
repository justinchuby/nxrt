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
