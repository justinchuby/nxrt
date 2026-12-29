import AVFoundation
import CoreImage
import UIKit

/// All capture state, including delegate callbacks and pending requests, is
/// confined to queue. Only the cropped Photo crosses the queue boundary.
final class LiveCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
  private let queue = DispatchQueue(label: "ai.nxrt.playground.camera", qos: .userInitiated)
  private let capture = AVCaptureSession()
  private let output = AVCaptureVideoDataOutput()
  private let context = CIContext()
  private var pending: CheckedContinuation<Photo, Error>?
  private var rotation: CGImagePropertyOrientation = .right
  private var request = 0
  private var stopped = false

  #if DEBUG && targetEnvironment(simulator)
  private static let fixture = ProcessInfo.processInfo.environment["NXRT_TEST_CAMERA"]
  #endif

  static func authorize() async throws {
    let denied = LabError("Camera access denied. Allow camera access in Settings or choose a photo.")
    #if DEBUG && targetEnvironment(simulator)
    if fixture == "frames" { return }
    if fixture == "denied" { throw denied }
    #endif
    guard AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) != nil else {
      throw LabError("Rear camera unavailable. Choose a photo instead.")
    }
    guard await AVCaptureDevice.requestAccess(for: .video) else { throw denied }
  }

  private func start() throws {
    guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
      throw LabError("Rear camera unavailable. Choose a photo instead.")
    }
    let input = try AVCaptureDeviceInput(device: device)
    guard capture.canAddInput(input) else { throw LabError("Cannot open the rear camera. Choose a photo instead.") }
    capture.addInput(input)
    if capture.canSetSessionPreset(.vga640x480) { capture.sessionPreset = .vga640x480 }
    output.alwaysDiscardsLateVideoFrames = true
    guard capture.canAddOutput(output) else { throw LabError("Cannot read camera frames. Choose a photo instead.") }
    capture.addOutput(output)
    output.setSampleBufferDelegate(self, queue: queue)
    capture.startRunning()
    guard capture.isRunning else { throw LabError("Camera unavailable. Close other camera apps and retry.") }
  }

  func next(_ orientation: CGImagePropertyOrientation) async throws -> Photo {
    try Task.checkCancellation()
    return try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        queue.async { [self] in
          guard !stopped, pending == nil else { return continuation.resume(throwing: CancellationError()) }
          do {
            #if DEBUG && targetEnvironment(simulator)
            if Self.fixture == "frames" {
              guard let url = Bundle.main.url(forResource: "chelsea", withExtension: "png"),
                    let image = CIImage(contentsOf: url) else { throw LabError("Missing camera fixture.") }
              return continuation.resume(returning: try photo(image.oriented(.left), rotation: .right))
            }
            #endif
            if request == 0 { try start() }
            request += 1
            rotation = orientation
            pending = continuation
            queue.asyncAfter(deadline: .now() + 8) { [weak self, request] in
              guard let self, self.request == request else { return }
              self.pending?.resume(throwing: LabError("Camera timed out. Retry or choose a photo."))
              self.pending = nil
            }
          } catch { continuation.resume(throwing: error) }
        }
      }
    } onCancel: {
      self.queue.async { self.shutdown() }
    }
  }

  private func photo(_ image: CIImage, rotation: CGImagePropertyOrientation) throws -> Photo {
    let upright = image.oriented(rotation)
    guard let cg = context.createCGImage(upright, from: upright.extent) else {
      throw LabError("Cannot convert the camera frame. Choose a photo instead.")
    }
    return try Photo(cg)
  }

  func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                     from connection: AVCaptureConnection) {
    guard let pending, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
    self.pending = nil
    pending.resume(with: Result { try photo(CIImage(cvPixelBuffer: buffer), rotation: rotation) })
  }

  private func shutdown() {
    guard !stopped else { return }
    stopped = true
    pending?.resume(throwing: CancellationError())
    pending = nil
    output.setSampleBufferDelegate(nil, queue: nil)
    if capture.isRunning { capture.stopRunning() }
  }

  func stop() async {
    await withCheckedContinuation { done in
      queue.async {
        self.shutdown()
        done.resume()
      }
    }
  }
}
