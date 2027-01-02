import AVFoundation
import CoreImage
import UIKit

/// All capture state, including delegate callbacks and pending requests, is
/// confined to queue. Only the timed photo crosses the queue boundary.
final class LiveCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
  private let queue = DispatchQueue(label: "ai.nxrt.playground.camera", qos: .userInitiated)
  private let capture = AVCaptureSession()
  private let output = AVCaptureVideoDataOutput()
  private let context = CIContext()
  struct Frame: Sendable {
    let photo: Photo
    let captureUs: Int64
  }

  private let front: Bool
  init(front: Bool = false) { self.front = front; super.init() }
  private var pending: CheckedContinuation<Frame, Error>?
  private var rotation: CGImagePropertyOrientation = .right
  private var request = 0
  private var stopped = false

  #if DEBUG && targetEnvironment(simulator)
  private static let fixture = ProcessInfo.processInfo.environment["NXRT_TEST_CAMERA"]
  private var sampleFrames = LiveCamera.fixture == "frames"
  func useSampleFrames() async {
    await withCheckedContinuation { done in
      queue.async { self.sampleFrames = true; done.resume() }
    }
  }
  #endif

  static func authorize(front: Bool = false) async throws {
    let denied = LabError("Camera access denied. Allow camera access in Settings or choose a photo.")
    #if DEBUG && targetEnvironment(simulator)
    if fixture == "frames" { return }
    if fixture == "denied" { throw denied }
    #endif
    guard AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: front ? .front : .back) != nil else {
      throw LabError("Selected camera unavailable. Try another camera.")
    }
    guard await AVCaptureDevice.requestAccess(for: .video) else { throw denied }
  }

  private func start() throws {
    guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: front ? .front : .back) else {
      throw LabError("Selected camera unavailable. Try another camera.")
    }
    let input = try AVCaptureDeviceInput(device: device)
    guard capture.canAddInput(input) else { throw LabError("Cannot open the selected camera. Try another camera.") }
    capture.addInput(input)
    if capture.canSetSessionPreset(.vga640x480) { capture.sessionPreset = .vga640x480 }
    output.alwaysDiscardsLateVideoFrames = true
    guard capture.canAddOutput(output) else { throw LabError("Cannot read camera frames. Choose a photo instead.") }
    capture.addOutput(output)
    if let connection = output.connection(with: .video), connection.isVideoMirroringSupported {
      connection.automaticallyAdjustsVideoMirroring = false
      connection.isVideoMirrored = false
    }
    output.setSampleBufferDelegate(self, queue: queue)
    capture.startRunning()
    guard capture.isRunning else { throw LabError("Camera unavailable. Close other camera apps and retry.") }
  }

  func next(_ orientation: CGImagePropertyOrientation) async throws -> Photo {
    try await nextFrame(orientation).photo
  }

  func nextFrame(_ orientation: CGImagePropertyOrientation) async throws -> Frame {
    try Task.checkCancellation()
    return try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        queue.async { [self] in
          guard !stopped, pending == nil else { return continuation.resume(throwing: CancellationError()) }
          do {
            #if DEBUG && targetEnvironment(simulator)
            if sampleFrames {
              guard let url = Bundle.main.url(forResource: "chelsea", withExtension: "png"),
                    let image = CIImage(contentsOf: url) else { throw LabError("Missing camera fixture.") }
              return continuation.resume(returning: Frame(photo: try photo(image.oriented(.left), rotation: .right),
                captureUs: Int64(DispatchTime.now().uptimeNanoseconds / 1_000)))
            }
            #endif
            if request == 0 { try start() }
            request += 1
            rotation = front && orientation == .up ? .down : front && orientation == .down ? .up : orientation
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
    pending.resume(with: Result {
      let time = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        .convertScale(1_000_000, method: .roundTowardZero)
      guard time.isNumeric, time.value >= 0 else { throw LabError("Missing camera timestamp. Restart capture.") }
      return Frame(photo: try photo(CIImage(cvPixelBuffer: buffer), rotation: rotation), captureUs: time.value)
    })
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
