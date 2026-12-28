//! Encoded video input: bounded external-codec decoding and exact frame
//! sampling contracts.
//!
//! No video codec is linked into nxrt. [`FfmpegVideoDecoder`] runs explicitly
//! configured `ffmpeg` and `ffprobe` executables with a byte, frame, pixel and
//! wall-clock budget. It never searches `PATH`; callers that do not configure a
//! codec directory get an actionable error and image/text requests are
//! unaffected.
use anyhow::{Context, bail, ensure};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::mpsc,
    time::{Duration, Instant},
};

/// Source video facts after applying the stored pixel aspect ratio and
/// container rotation, as the FFmpeg decoder will emit frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoStreamInfo {
    /// Displayed frame width and height in pixels.
    pub width: u32,
    pub height: u32,
    /// Declared `r_frame_rate`.
    pub fps: f32,
    /// Declared frame count, or `round(duration * fps)` when the container
    /// omits it.
    pub frame_count: u32,
}

/// Sampled source frames in index order, each packed RGB24 at
/// `info.width x info.height`.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledVideo {
    pub info: VideoStreamInfo,
    pub indices: Vec<u32>,
    pub frames: Vec<Vec<u8>>,
}

/// Hard limits for one encoded video request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoDecodeLimits {
    pub max_encoded_bytes: usize,
    pub max_source_frames: u32,
    pub max_frame_pixels: u64,
    pub max_sampled_frames: usize,
    /// Total packed RGB24 bytes of all sampled frames held at once.
    pub max_sampled_bytes: u64,
    pub timeout: Duration,
}

impl Default for VideoDecodeLimits {
    fn default() -> Self {
        Self {
            max_encoded_bytes: 256 * 1024 * 1024,
            max_source_frames: 216_000,
            max_frame_pixels: 3840 * 2160,
            max_sampled_frames: 600,
            max_sampled_bytes: 1 << 30,
            timeout: Duration::from_secs(120),
        }
    }
}

/// Frame sampling used by Muse Glimmer: `sample_fps` with an even frame count
/// in `2..=max_frames`, matching llama.cpp b13581 `mtmd_video_config_init` and
/// the PyTorch `linspace(...).long()` index rounding it reproduces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvenLinspaceSampling {
    pub sample_fps: f32,
    pub max_frames: u32,
}

impl EvenLinspaceSampling {
    /// Selected source frame indices, strictly in source order.
    pub fn indices(&self, frame_count: u32, fps: f32) -> anyhow::Result<Vec<u32>> {
        ensure!(
            frame_count > 0 && fps.is_finite() && fps > 0.,
            "video declares {frame_count} frames at {fps} fps; supply a video with at least one decodable frame and a positive frame rate"
        );
        ensure!(
            self.sample_fps.is_finite() && self.sample_fps > 0. && self.max_frames >= 2,
            "video sampling needs a positive rate and at least two frames, got {} fps and {} frames",
            self.sample_fps,
            self.max_frames
        );
        let source = i64::from(frame_count);
        let mut n = (source as f64 * f64::from(self.sample_fps) / f64::from(fps)) as i64;
        n = n.min(i64::from(self.max_frames).min(source));
        n = (n / 2 * 2).max(2).min(source);
        let n = n as usize;
        let last = if n > 1 && frame_count > 1 {
            frame_count - 1
        } else {
            0
        };
        let step = if n > 1 {
            last as f32 / (n - 1) as f32
        } else {
            0.
        };
        let mut indices = (0..n.saturating_sub(1))
            .map(|i| {
                if i < n / 2 {
                    (i as f32 * step) as u32
                } else {
                    (-step).mul_add((n - 1 - i) as f32, last as f32) as u32
                }
            })
            .collect::<Vec<_>>();
        indices.push(last);
        Ok(indices)
    }
}

/// Decodes encoded video with external FFmpeg executables under hard limits.
#[derive(Clone, Debug)]
pub struct FfmpegVideoDecoder {
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
    limits: VideoDecodeLimits,
}

impl FfmpegVideoDecoder {
    /// Use `ffmpeg` and `ffprobe` from one explicitly configured directory.
    pub fn from_directory(directory: &Path, limits: VideoDecodeLimits) -> anyhow::Result<Self> {
        let exe = |name: &str| {
            let path = directory.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
            ensure!(
                path.is_file(),
                "video decoding needs {name} at {}; install FFmpeg and pass its bin directory explicitly",
                path.display()
            );
            Ok(path)
        };
        ensure!(
            limits.max_encoded_bytes > 0
                && limits.max_source_frames > 0
                && limits.max_frame_pixels > 0
                && limits.max_sampled_frames > 0
                && limits.max_sampled_bytes > 0
                && !limits.timeout.is_zero(),
            "video decode limits must all be positive, got {limits:?}"
        );
        Ok(Self {
            ffmpeg: exe("ffmpeg")?,
            ffprobe: exe("ffprobe")?,
            limits,
        })
    }

    pub fn limits(&self) -> VideoDecodeLimits {
        self.limits
    }

    fn admit(&self, encoded: &[u8]) -> anyhow::Result<()> {
        ensure!(
            !encoded.is_empty() && encoded.len() <= self.limits.max_encoded_bytes,
            "encoded video has {} bytes, outside its nonempty {}-byte input budget; shorten or recompress the video",
            encoded.len(),
            self.limits.max_encoded_bytes
        );
        Ok(())
    }

    /// Read displayed geometry, frame rate and frame count without decoding pixels.
    pub fn probe(&self, encoded: &[u8]) -> anyhow::Result<VideoStreamInfo> {
        Ok(self.probe_stream(encoded)?.displayed)
    }

    fn probe_stream(&self, encoded: &[u8]) -> anyhow::Result<ProbedStream> {
        self.admit(encoded)?;
        let mut command = Command::new(&self.ffprobe);
        command.args([
            "-v",
            "error",
            "-read_ahead_limit",
            "-1",
            "-show_entries",
            "stream=width,height,sample_aspect_ratio,r_frame_rate,nb_frames,duration:stream_side_data=rotation",
            "-select_streams",
            "v:0",
            "-of",
            "default=noprint_wrappers=1",
            "-i",
            "cache:pipe:0",
        ]);
        let output = run_bounded(command, encoded, 64 * 1024, self.limits.timeout, |_| {
            Ok(Flow::Continue)
        })
        .context("probe the encoded video stream with ffprobe")?;
        let info = parse_probe(&String::from_utf8_lossy(&output.stdout))?;
        self.check_info(info)?;
        Ok(info)
    }

    fn check_info(&self, info: ProbedStream) -> anyhow::Result<()> {
        let d = info.displayed;
        ensure!(
            u64::from(d.width) * u64::from(d.height) <= self.limits.max_frame_pixels
                && u64::from(info.coded.0) * u64::from(info.coded.1)
                    <= self.limits.max_frame_pixels,
            "video frames are {}x{} pixels, above the {}-pixel frame limit; downscale the video",
            d.width,
            d.height,
            self.limits.max_frame_pixels
        );
        ensure!(
            d.frame_count <= self.limits.max_source_frames,
            "video declares {} frames, above the {}-frame source limit; trim the video",
            d.frame_count,
            self.limits.max_source_frames
        );
        Ok(())
    }

    /// Decode exactly `count` evenly spaced frames using left endpoints of
    /// equal intervals over the source frame count, starting at frame zero.
    /// A clip with fewer than `count` frames is rejected, not padded.
    pub fn decode_uniform_frame_count(
        &self,
        encoded: &[u8],
        count: NonZeroU32,
    ) -> anyhow::Result<SampledVideo> {
        ensure!(
            count.get() as usize <= self.limits.max_sampled_frames,
            "requested {count} uniformly sampled frames, above the {}-frame decode limit; lower the requested frame count or configure a larger limit",
            self.limits.max_sampled_frames
        );
        self.decode_sampled(encoded, |info| {
            uniform_frame_indices(info.frame_count, count)
        })
    }

    /// Decode every source frame in order and keep exactly the frames named by
    /// `select(info)`, which must be strictly increasing and in range.
    pub fn decode_sampled(
        &self,
        encoded: &[u8],
        select: impl FnOnce(&VideoStreamInfo) -> anyhow::Result<Vec<u32>>,
    ) -> anyhow::Result<SampledVideo> {
        let probed = self.probe_stream(encoded)?;
        let info = probed.displayed;
        let indices = select(&info)?;
        ensure!(
            !indices.is_empty()
                && indices.len() <= self.limits.max_sampled_frames
                && indices.windows(2).all(|w| w[0] < w[1])
                && indices.last().is_some_and(|&i| i < info.frame_count),
            "video frame selection must be 1..={} strictly increasing indices below {}, got {} indices; fix the sampling contract",
            self.limits.max_sampled_frames,
            info.frame_count,
            indices.len()
        );
        let frame_bytes = (info.width as usize)
            .checked_mul(info.height as usize)
            .and_then(|n| n.checked_mul(3))
            .context("video frame byte size overflows")?;
        let mut command = Command::new(&self.ffmpeg);
        command.args([
            "-nostdin",
            "-loglevel",
            "error",
            "-read_ahead_limit",
            "-1",
            "-i",
            "cache:pipe:0",
        ]);
        // Like llama.cpp b13581, scale only for a non-square pixel aspect ratio;
        // B=0 C=0.5 bicubic on RGB is closest to Pillow.
        if probed.coded != (info.width, info.height) {
            command.args([
                "-vf",
                &format!(
                    "format=rgb24,scale={}:{}:flags=bicubic+accurate_rnd+full_chroma_int:param0=0:param1=0.5",
                    info.width, info.height
                ),
            ]);
        }
        command.args([
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]);
        let mut collector =
            FrameCollector::new(&indices, frame_bytes, self.limits.max_sampled_bytes)?;
        // Decoding stops after the last wanted frame, so this only guards
        // against streams far longer than the source-frame limit.
        let limit = u64::from(self.limits.max_source_frames).saturating_mul(frame_bytes as u64);
        run_bounded(command, encoded, limit, self.limits.timeout, |chunk| {
            collector.push(chunk)
        })
        .context("decode the encoded video stream with ffmpeg")?;
        let frames = collector.finish(info.frame_count)?;
        Ok(SampledVideo {
            info,
            indices,
            frames,
        })
    }
}

fn uniform_frame_indices(source_frames: u32, count: NonZeroU32) -> anyhow::Result<Vec<u32>> {
    let n = count.get();
    ensure!(
        n <= source_frames,
        "uniform video sampling needs {n} frames, but the video declares {source_frames}; supply a longer clip or request fewer frames"
    );
    Ok((0..n)
        .map(|i| (u64::from(i) * u64::from(source_frames) / u64::from(n)) as u32)
        .collect())
}

#[derive(Clone, Copy, Debug)]
struct ProbedStream {
    displayed: VideoStreamInfo,
    coded: (u32, u32),
}

fn parse_rational(value: &str) -> Option<f32> {
    match value.split_once('/') {
        Some((n, d)) => {
            let (n, d) = (n.trim().parse::<f64>().ok()?, d.trim().parse::<f64>().ok()?);
            (d != 0.).then(|| (n / d) as f32)
        }
        None => value.trim().parse::<f32>().ok(),
    }
}

fn parse_probe(text: &str) -> anyhow::Result<ProbedStream> {
    let fields = text
        .lines()
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.trim(), v.trim()))
        .collect::<BTreeMap<_, _>>();
    let number = |key: &str| fields.get(key).and_then(|v| v.parse::<u32>().ok());
    let (Some(width), Some(height)) = (number("width"), number("height")) else {
        bail!(
            "ffprobe found no video stream with dimensions; supply a video with a decodable video track"
        );
    };
    ensure!(
        width > 0 && height > 0,
        "ffprobe reported an empty {width}x{height} video stream; supply a valid video"
    );
    let fps = fields
        .get("r_frame_rate")
        .and_then(|v| parse_rational(v))
        .filter(|f| f.is_finite() && *f > 0.)
        .context("ffprobe reported no positive video frame rate; re-encode the video with a constant frame rate")?;
    let mut displayed_width = width;
    let mut displayed_height = height;
    if let Some((n, d)) = fields
        .get("sample_aspect_ratio")
        .and_then(|v| v.split_once(':'))
        .and_then(|(n, d)| Some((n.parse::<f64>().ok()?, d.parse::<f64>().ok()?)))
        .filter(|&(_, d)| d > 0.)
    {
        let sar = n / d;
        if (0.1..=10.).contains(&sar) {
            displayed_width = (f64::from(width) * sar).round_ties_even() as u32;
        }
    }
    let mut coded = (width, height);
    if fields
        .get("rotation")
        .and_then(|v| v.parse::<i32>().ok())
        .is_some_and(|r| r % 180 == 90 || r % 180 == -90)
    {
        std::mem::swap(&mut displayed_width, &mut displayed_height);
        coded = (height, width);
    }
    ensure!(
        displayed_width > 0 && displayed_height > 0,
        "video pixel aspect ratio produced an empty {displayed_width}x{displayed_height} frame; re-encode with square pixels"
    );
    let frame_count = number("nb_frames").filter(|&n| n > 0).or_else(|| {
        let duration = fields.get("duration")?.parse::<f32>().ok()?;
        let n = (f64::from(duration) * f64::from(fps)).round_ties_even();
        (n >= 1. && n <= f64::from(u32::MAX)).then_some(n as u32)
    });
    let frame_count = frame_count.context(
        "ffprobe reported neither a frame count nor a duration; re-encode the video into a container that records them",
    )?;
    Ok(ProbedStream {
        displayed: VideoStreamInfo {
            width: displayed_width,
            height: displayed_height,
            fps,
            frame_count,
        },
        coded,
    })
}

struct BoundedOutput {
    stdout: Vec<u8>,
}

/// Whether a stdout consumer needs more output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flow {
    Continue,
    Done,
}

/// Splits packed RGB24 output into frames and keeps the wanted indices.
struct FrameCollector<'a> {
    wanted: &'a [u32],
    frame_bytes: usize,
    frames: Vec<Vec<u8>>,
    partial: Vec<u8>,
    current: u32,
}

impl<'a> FrameCollector<'a> {
    fn new(wanted: &'a [u32], frame_bytes: usize, max_bytes: u64) -> anyhow::Result<Self> {
        ensure!(
            frame_bytes > 0,
            "video frames must have a positive byte size"
        );
        let total = (wanted.len() as u64).saturating_mul(frame_bytes as u64);
        ensure!(
            total <= max_bytes,
            "{} sampled video frames of {frame_bytes} RGB bytes need {total} bytes, above the {max_bytes}-byte sampled-frame budget; downscale or shorten the video, or raise the budget",
            wanted.len()
        );
        Ok(Self {
            wanted,
            frame_bytes,
            frames: Vec::with_capacity(wanted.len()),
            partial: Vec::with_capacity(frame_bytes),
            current: 0,
        })
    }

    fn push(&mut self, mut chunk: &[u8]) -> anyhow::Result<Flow> {
        while !chunk.is_empty() && self.frames.len() < self.wanted.len() {
            let take = (self.frame_bytes - self.partial.len()).min(chunk.len());
            self.partial.extend_from_slice(&chunk[..take]);
            chunk = &chunk[take..];
            if self.partial.len() == self.frame_bytes {
                if self.wanted.get(self.frames.len()) == Some(&self.current) {
                    let frame =
                        std::mem::replace(&mut self.partial, Vec::with_capacity(self.frame_bytes));
                    self.frames.push(frame);
                } else {
                    self.partial.clear();
                }
                self.current = self
                    .current
                    .checked_add(1)
                    .context("video frame counter overflowed")?;
            }
        }
        Ok(if self.frames.len() == self.wanted.len() {
            Flow::Done
        } else {
            Flow::Continue
        })
    }

    fn finish(self, declared: u32) -> anyhow::Result<Vec<Vec<u8>>> {
        ensure!(
            self.frames.len() == self.wanted.len(),
            "ffmpeg produced {} whole frames but the video declared {declared}; sampled frame {} is missing; re-encode the video with an accurate frame count",
            self.current,
            self.wanted[self.frames.len()],
        );
        Ok(self.frames)
    }
}

/// Run `command`, stream `input` to stdin, and hand stdout chunks to `sink`
/// (or collect them when the sink is a no-op probe). Kills the child on
/// timeout, output overflow or sink error.
fn run_bounded(
    mut command: Command,
    input: &[u8],
    max_stdout: u64,
    timeout: Duration,
    mut sink: impl FnMut(&[u8]) -> anyhow::Result<Flow>,
) -> anyhow::Result<BoundedOutput> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let program = command.get_program().to_string_lossy().into_owned();
    let mut child = command
        .spawn()
        .with_context(|| format!("start {program}; check that the configured FFmpeg directory contains a runnable executable"))?;
    let result = drive(&mut child, input, max_stdout, timeout, &mut sink, &program);
    match result {
        Ok((output, false)) => Ok(output),
        Ok((output, true)) => {
            let _ = child.kill();
            let _ = child.wait();
            Ok(output)
        }
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(error)
        }
    }
}

fn drive(
    child: &mut Child,
    input: &[u8],
    max_stdout: u64,
    timeout: Duration,
    sink: &mut impl FnMut(&[u8]) -> anyhow::Result<Flow>,
    program: &str,
) -> anyhow::Result<(BoundedOutput, bool)> {
    let deadline = Instant::now() + timeout;
    let mut stdin = child.stdin.take().context("child stdin was not piped")?;
    let mut stdout = child.stdout.take().context("child stdout was not piped")?;
    let mut stderr = child.stderr.take().context("child stderr was not piped")?;
    let input = input.to_vec();
    // Decoders may stop reading early; a broken pipe is not an error here.
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&input);
    });
    let error_reader = std::thread::spawn(move || {
        let mut text = Vec::new();
        let _ = (&mut stderr).take(16 * 1024).read_to_end(&mut text);
        String::from_utf8_lossy(&text).into_owned()
    });
    let (sender, receiver) = mpsc::sync_channel::<std::io::Result<Vec<u8>>>(4);
    let reader = std::thread::spawn(move || {
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            match stdout.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => {
                    if sender.send(Ok(buffer[..n].to_vec())).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    let _ = sender.send(Err(error));
                    break;
                }
            }
        }
    });
    let mut collected = Vec::new();
    let mut total = 0u64;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        ensure!(
            !remaining.is_zero(),
            "{program} exceeded its {}s time limit; shorten the video or raise the decode timeout",
            timeout.as_secs_f32()
        );
        match receiver.recv_timeout(remaining) {
            Ok(chunk) => {
                let chunk = chunk.with_context(|| format!("read {program} output"))?;
                total += chunk.len() as u64;
                ensure!(
                    total <= max_stdout,
                    "{program} produced more than its {max_stdout}-byte output budget; the video has more frames than it declares, re-encode it"
                );
                let flow = sink(&chunk)?;
                if collected.len() < 64 * 1024 {
                    collected.extend_from_slice(&chunk);
                }
                if flow == Flow::Done {
                    // Dropping the receiver unblocks the reader once the child is killed.
                    drop(receiver);
                    return Ok((BoundedOutput { stdout: collected }, true));
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => bail!(
                "{program} exceeded its {}s time limit; shorten the video or raise the decode timeout",
                timeout.as_secs_f32()
            ),
        }
    }
    let _ = reader.join();
    let _ = writer.join();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        ensure!(
            Instant::now() < deadline,
            "{program} did not exit within its {}s time limit",
            timeout.as_secs_f32()
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    let errors = error_reader.join().unwrap_or_default();
    ensure!(
        status.success(),
        "{program} failed with {status}: {}; supply a complete video in a format the configured FFmpeg build decodes",
        errors.trim()
    );
    Ok((BoundedOutput { stdout: collected }, false))
}

/// Elapsed-time label for the ordered frame pair starting at `source_index`:
/// `Time: %.1fs`, preceded by the frame separator for every pair but the first.
pub fn elapsed_seconds_pair_label(
    source_index: u32,
    fps: f32,
    first: bool,
    separator: &str,
) -> String {
    let seconds = f64::from(source_index) / f64::from(fps);
    if first {
        format!("Time: {seconds:.1}s")
    } else {
        format!("{separator}Time: {seconds:.1}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MUSE: EvenLinspaceSampling = EvenLinspaceSampling {
        sample_fps: 2.,
        max_frames: 600,
    };

    #[test]
    fn fixed_count_sampling_uses_interval_starts_and_rejects_short_clips() {
        let eight = NonZeroU32::new(8).unwrap();
        assert_eq!(
            uniform_frame_indices(19, eight).unwrap(),
            [0, 2, 4, 7, 9, 11, 14, 16]
        );
        assert_eq!(
            uniform_frame_indices(8, eight).unwrap(),
            [0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(
            uniform_frame_indices(u32::MAX, NonZeroU32::new(3).unwrap()).unwrap(),
            [0, 1_431_655_765, 2_863_311_530]
        );
        let error = uniform_frame_indices(7, eight).unwrap_err().to_string();
        assert!(
            error.contains("needs 8 frames") && error.contains("declares 7"),
            "{error}"
        );
    }

    #[test]
    fn fixed_count_sampling_checks_decode_limit_before_invoking_codec() {
        let decoder = FfmpegVideoDecoder {
            ffmpeg: PathBuf::new(),
            ffprobe: PathBuf::new(),
            limits: VideoDecodeLimits {
                max_sampled_frames: 7,
                ..Default::default()
            },
        };
        let error = decoder
            .decode_uniform_frame_count(&[], NonZeroU32::new(8).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains("above the 7-frame decode limit"), "{error}");
    }

    #[test]
    fn uniform_video_preprocessing_rejects_frame_counts_above_spatial_limit() {
        let decoder = FfmpegVideoDecoder {
            ffmpeg: PathBuf::new(),
            ffprobe: PathBuf::new(),
            limits: VideoDecodeLimits::default(),
        };
        let preprocessor = crate::image::ImagePreprocessor::from_input(&[1, 3, 2, 2]).unwrap();
        let limit = crate::image::MAX_IMAGE_COUNT;
        let count = NonZeroU32::new(u32::try_from(limit + 1).unwrap()).unwrap();
        let error = preprocessor
            .preprocess_uniform_video(&decoder, &[], count)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("image program limit of {limit}")),
            "{error}"
        );
    }

    #[test]
    fn even_linspace_matches_oracle_sampling() {
        // 4 frames at 4 fps: 2 fps target gives exactly the endpoints.
        assert_eq!(MUSE.indices(4, 4.).unwrap(), [0, 3]);
        // 300 frames at 30 fps: 20 frames, float32 linspace truncated per half.
        let got = MUSE.indices(300, 30.).unwrap();
        assert_eq!(got.len(), 20);
        assert_eq!(&got[..3], &[0, 15, 31]);
        assert_eq!(*got.last().unwrap(), 299);
        assert!(got.windows(2).all(|w| w[0] < w[1]));
        // Odd raw counts round down to even and never drop below two frames.
        assert_eq!(MUSE.indices(7, 2.).unwrap().len(), 6);
        assert_eq!(MUSE.indices(5, 100.).unwrap(), [0, 4]);
        // A single source frame is kept alone and paired by duplication later.
        assert_eq!(MUSE.indices(1, 30.).unwrap(), [0]);
        // The cap applies before evening.
        assert_eq!(MUSE.indices(100_000, 2.).unwrap().len(), 600);
        assert!(MUSE.indices(0, 30.).is_err());
        assert!(MUSE.indices(10, 0.).is_err());
    }

    #[test]
    fn probe_output_applies_aspect_rotation_and_duration() {
        let parsed = parse_probe(
            "width=224\nheight=168\nsample_aspect_ratio=1:1\nr_frame_rate=4/1\nnb_frames=4\nduration=1.000000\n",
        )
        .unwrap();
        assert_eq!(
            parsed.displayed,
            VideoStreamInfo {
                width: 224,
                height: 168,
                fps: 4.,
                frame_count: 4
            }
        );
        let parsed = parse_probe(
            "width=100\nheight=50\nsample_aspect_ratio=2:1\nr_frame_rate=30000/1001\nnb_frames=N/A\nduration=2.002\nrotation=-90\n",
        )
        .unwrap();
        assert_eq!((parsed.displayed.width, parsed.displayed.height), (50, 200));
        assert_eq!(parsed.displayed.frame_count, 60);
        assert!(parse_probe("r_frame_rate=4/1\n").is_err());
        assert!(parse_probe("width=4\nheight=4\nr_frame_rate=0/0\nnb_frames=2\n").is_err());
        assert!(parse_probe("width=4\nheight=4\nr_frame_rate=4/1\n").is_err());
    }

    #[test]
    fn timestamps_match_oracle_format() {
        assert_eq!(
            elapsed_seconds_pair_label(0, 4., true, "<|sep|>"),
            "Time: 0.0s"
        );
        assert_eq!(
            elapsed_seconds_pair_label(15, 30., false, "<|sep|>"),
            "<|sep|>Time: 0.5s"
        );
        assert_eq!(
            elapsed_seconds_pair_label(299, 29.97, false, "|"),
            "|Time: 10.0s"
        );
    }

    #[test]
    fn frame_collector_stops_after_last_wanted_frame() {
        let wanted = [1, 3];
        let mut collector = FrameCollector::new(&wanted, 2, 4).unwrap();
        // Frames 0..=2 arrive split across chunks; frame 3 completes the set.
        assert_eq!(collector.push(&[0, 0, 1]).unwrap(), Flow::Continue);
        assert_eq!(collector.push(&[1, 2, 2, 3]).unwrap(), Flow::Continue);
        // Extra frames beyond the declared count are ignored once done.
        assert_eq!(collector.push(&[3, 4, 4, 5, 5]).unwrap(), Flow::Done);
        assert_eq!(collector.finish(4).unwrap(), [vec![1, 1], vec![3, 3]]);
    }

    #[test]
    fn frame_collector_reports_short_streams_and_byte_budget() {
        let wanted = [0, 5];
        let mut collector = FrameCollector::new(&wanted, 3, 6).unwrap();
        assert_eq!(collector.push(&[9; 9]).unwrap(), Flow::Continue);
        let error = collector.finish(6).unwrap_err().to_string();
        assert!(
            error.contains("produced 3 whole frames") && error.contains("frame 5"),
            "{error}"
        );
        let error = FrameCollector::new(&wanted, 3, 5)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("6 bytes") && error.contains("5-byte"),
            "{error}"
        );
        // The defaults cap 600 4K frames far below their ~15 GB raw size.
        let frame = 3840 * 2160 * 3;
        assert!(
            FrameCollector::new(
                &[0; 600],
                frame,
                VideoDecodeLimits::default().max_sampled_bytes
            )
            .is_err()
        );
    }

    #[test]
    fn unconfigured_codec_directory_is_actionable() {
        let error = FfmpegVideoDecoder::from_directory(
            Path::new("definitely-missing-ffmpeg-dir"),
            VideoDecodeLimits::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("install FFmpeg"), "{error}");
    }
}
