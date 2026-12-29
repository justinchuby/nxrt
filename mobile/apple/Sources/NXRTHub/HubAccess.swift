import Foundation

/// A single in-memory login. Revoke on sign-out and use a new instance for a new account.
/// The lock protects both the credential and the set of outstanding network sessions.
public final class HubAccess: @unchecked Sendable, CustomStringConvertible, CustomReflectable {
  private let lock = NSLock()
  private var token: String?
  private var sessions: [ObjectIdentifier: URLSession] = [:]

  public init(token: String) throws {
    guard (1...4096).contains(token.utf8.count),
          token.utf8.allSatisfy({ (33...126).contains($0) }) else {
      throw HubError("Invalid Hub token. Supply a nonempty token without whitespace or control characters.")
    }
    self.token = token
  }

  public var description: String { "HubAccess(redacted)" }
  public var customMirror: Mirror { Mirror(self, children: [:]) }

  /// Local revocation. Already committed files and server-side grants are unaffected.
  public func revoke() {
    let active = lock.withLock {
      token = nil
      let active = Array(sessions.values)
      sessions.removeAll()
      return active
    }
    // Only the transfer owner invalidates its session. A concurrent task creation
    // on an invalidated session can raise an Objective-C exception.
    for session in active {
      session.getAllTasks { tasks in tasks.forEach { $0.cancel() } }
    }
  }

  func register(_ session: URLSession) throws {
    try lock.withLock {
      guard token != nil else { throw CancellationError() }
      sessions[ObjectIdentifier(session)] = session
    }
  }

  func remove(_ session: URLSession) {
    lock.withLock { sessions[ObjectIdentifier(session)] = nil }
  }

  func check() throws {
    try lock.withLock {
      guard token != nil else { throw CancellationError() }
    }
  }

  func authorize(_ request: inout URLRequest) throws {
    try lock.withLock {
      guard let token else { throw CancellationError() }
      request.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
    }
  }
}
