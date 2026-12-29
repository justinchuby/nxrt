import Foundation
import NXRTModelSource

extension HubArtifact: ModelSource {
  public var filename: String { url.lastPathComponent }

  public func stage(in directory: URL, policy: StagingPolicy,
                    progress: @escaping TransferProgress) async throws -> URL {
    guard bytes <= policy.maxBytes else { throw HubError("Pinned file exceeds the model limit. Review the file size.") }
    return try await download(to: directory, cache: policy.partials, configuration: .ephemeral,
                              availableBytes: policy.availableBytes) { progress($0, $1) }
  }
}
