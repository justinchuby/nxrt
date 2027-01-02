import Foundation
import NXRTHub
import NXRTHuggingFace

// Share the official Hugging Face cache with other Swift clients.
let playgroundDownloads = HubInstaller(directory: .applicationSupportDirectory) { HuggingFaceSource($0) }
