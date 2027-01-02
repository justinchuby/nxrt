//! Energy-based endpointing for recognizers that re-encode each draft.
//! Silence is measured over fixed frames, independently of source packets.
use anyhow::{Context, Result, ensure};

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    version: u32,
    sample_rate: u32,
    frame_samples: usize,
    silence_mean_square: f32,
    silence_samples: usize,
    keep_silence_samples: usize,
    minimum_samples: usize,
    maximum_samples: usize,
    draft_samples: Vec<usize>,
}

pub const ID: &str = "pkg.nxrt.speech.utterances";
pub(crate) const CONTRACT: &str = "pkg.nxrt.speech.utterances@1";

#[derive(Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub recognizer: String,
    segments: Policy,
}

fn policy(source: &[u8]) -> Result<Policy> {
    use nxrt_metadata::program::{Limits, discover};

    let standalone = match serde_json::from_slice::<Policy>(source) {
        Ok(policy) => return Ok(policy),
        Err(error) => error,
    };
    let Some(checked) = discover(std::str::from_utf8(source)?, Limits::default())? else {
        return Err(standalone).context("provide an utterance policy v1 or v3 workflow metadata");
    };
    let doc = checked.document();
    let mut views = doc
        .interfaces
        .values()
        .filter(|v| v.contract.as_deref() == Some(CONTRACT));
    let view = views
        .next()
        .with_context(|| format!("declare a {CONTRACT} interface"))?;
    ensure!(
        views.next().is_none(),
        "select one {CONTRACT} interface through model inspection"
    );
    Ok(binding(&checked, view)?.segments)
}

pub(crate) fn binding(
    checked: &nxrt_metadata::program::CheckedDocument,
    view: &nxrt_metadata::program::Interface,
) -> Result<Binding> {
    use super::paired::program as speech;
    let doc = checked.document();
    ensure!(
        view.contract.as_deref() == Some(CONTRACT)
            && view.inputs.is_none()
            && view.outputs.is_none()
            && view.program.is_none(),
        "declare a {CONTRACT} interface with encode and decode roles and no tensor aliases"
    );
    let binding: Binding = serde_json::from_value(serde_json::to_value(&view.parameters)?)
        .context("declare recognizer and segments in the utterance interface")?;
    let target = doc
        .interfaces
        .get(&binding.recognizer)
        .with_context(|| format!("declare speech interface {:?}", binding.recognizer))?;
    ensure!(
        target.contract.as_deref() == Some(speech::CONTRACT) && target.programs == view.programs,
        "bind recognizer {:?} to a paired speech interface with matching encode and decode roles",
        binding.recognizer
    );
    let roles = speech::Roles::read(target, &doc.programs)?;
    roles.slot_root(checked)?;
    let frontend = roles.profile.frontend;
    let window = frontend
        .max_audio_clip_s
        .checked_mul(frontend.sampling_rate as usize)
        .context("speech window exceeds the host sample range")?;
    let p = &binding.segments;
    ensure!(
        p.sample_rate == frontend.sampling_rate && p.maximum_samples <= window,
        "set segments.sample_rate to {} Hz and maximum_samples to at most {window} for one caption per utterance",
        frontend.sampling_rate
    );
    p.validate(frontend.sampling_rate, window)?;
    Ok(binding)
}

impl Binding {
    /// Open a fresh segmenter under the caller's audio budget.
    pub fn open(&self, rate: u32, limit: usize) -> Result<Utterances> {
        Utterances::new(self.segments.clone(), rate, limit)
    }
}

/// A draft replaces the previous draft with the same start. A final closes
/// that utterance. The end includes any silence trimmed from the audio.
#[derive(Debug)]
pub struct Utterance<'a> {
    pub audio: &'a [f32],
    pub start: u64,
    pub end: u64,
    pub is_final: bool,
}

pub struct Utterances {
    policy: Policy,
    frame: Vec<f32>,
    audio: Vec<f32>,
    end: u64,
    quiet: usize,
    finished: bool,
    reset: bool,
}

impl Policy {
    fn validate(&self, rate: u32, limit: usize) -> Result<()> {
        let p = self;
        ensure!(
            p.version == 1,
            "unsupported utterance policy {}, use version 1",
            p.version
        );
        ensure!(
            rate != 0 && rate == p.sample_rate,
            "source rate {rate} Hz, provide {} Hz mono PCM",
            p.sample_rate
        );
        ensure!(
            p.frame_samples > 0
                && p.maximum_samples <= limit
                && p.minimum_samples > 0
                && p.minimum_samples <= p.maximum_samples
                && p.maximum_samples.is_multiple_of(p.frame_samples),
            "require positive minimum <= maximum <= host limit {limit} and whole frames per maximum utterance"
        );
        ensure!(
            p.silence_mean_square.is_finite()
                && p.silence_mean_square > 0.0
                && p.silence_samples > 0
                && p.silence_samples <= p.maximum_samples
                && p.keep_silence_samples <= p.silence_samples
                && p.silence_samples.is_multiple_of(p.frame_samples),
            "provide a positive energy threshold and a silence duration of whole frames within the utterance, retaining at most that duration"
        );
        ensure!(
            p.draft_samples.windows(2).all(|w| w[0] < w[1])
                && p.draft_samples
                    .iter()
                    .all(|&n| (p.minimum_samples..p.maximum_samples).contains(&n)
                        && n.is_multiple_of(p.frame_samples)),
            "choose increasing draft offsets on frame boundaries from the minimum up to but excluding the maximum"
        );
        Ok(())
    }
}

impl Utterances {
    pub fn open(document: &[u8], rate: u32, limit: usize) -> Result<Self> {
        let policy = policy(document).context("resolve utterance segmentation")?;
        Self::new(policy, rate, limit)
    }

    fn new(policy: Policy, rate: u32, limit: usize) -> Result<Self> {
        policy.validate(rate, limit)?;
        let p = &policy;
        let mut frame = Vec::new();
        let mut audio = Vec::new();
        frame
            .try_reserve_exact(p.frame_samples)
            .context("reduce the utterance frame size")?;
        audio
            .try_reserve_exact(p.maximum_samples)
            .context("reduce the utterance sample limit")?;
        Ok(Self {
            policy,
            frame,
            audio,
            end: 0,
            quiet: 0,
            finished: false,
            reset: false,
        })
    }

    pub fn packet_limit(&self) -> usize {
        self.policy.frame_samples
    }

    /// Supply up to one frame per call. Short packets are reblocked internally.
    /// An empty packet signals EOF. Repeated EOF returns no event.
    pub fn push(&mut self, packet: &[f32]) -> Result<Option<Utterance<'_>>> {
        let eof = packet.is_empty();
        ensure!(
            !self.finished || eof,
            "utterance input is closed, open a fresh stream"
        );
        if self.finished {
            return Ok(None);
        }
        let p = &self.policy;
        ensure!(
            packet.len() <= p.frame_samples && packet.iter().all(|x| x.is_finite()),
            "provide up to {} finite PCM samples per utterance packet",
            p.frame_samples
        );
        let take = packet.len().min(p.frame_samples - self.frame.len());
        let total = self.frame.len() + take;
        let next = self
            .end
            .checked_add(total as u64)
            .context("utterance clock exhausted, open a new stream")?;
        self.frame.extend_from_slice(&packet[..take]);
        if !eof && total < p.frame_samples {
            return Ok(None);
        }
        self.finished = eof;
        self.end = next;
        if self.reset {
            self.audio.clear();
            self.reset = false;
        }
        let silent = total == 0
            || self.frame.iter().fold(0f32, |sum, x| sum + x * x)
                < total as f32 * p.silence_mean_square;
        if !silent || !self.audio.is_empty() {
            self.audio.extend_from_slice(&self.frame);
            self.quiet = if silent { self.quiet + total } else { 0 };
        }
        self.frame.clear();
        self.frame.extend_from_slice(&packet[take..]);
        let n = self.audio.len();
        let is_final = eof || self.quiet >= p.silence_samples || n == p.maximum_samples;
        if !is_final && (silent || p.draft_samples.binary_search(&n).is_err()) {
            return Ok(None);
        }
        let keep = n - self.quiet.saturating_sub(p.keep_silence_samples);
        if is_final {
            self.reset = true;
            self.quiet = 0;
            if n < p.minimum_samples {
                self.audio.clear();
                return Ok(None);
            }
        }
        Ok(Some(Utterance {
            audio: &self.audio[..keep],
            start: self.end - n as u64,
            end: self.end,
            is_final,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POLICY: &[u8] =
        br#"{"version":1,"sample_rate":100,"frame_samples":10,"silence_mean_square":0.01,
        "silence_samples":80,"keep_silence_samples":15,"minimum_samples":30,
        "maximum_samples":1500,"draft_samples":[200,500,1000]}"#;

    #[test]
    fn arbitrary_packets_preserve_drafts_gaps_and_trimmed_tail() -> Result<()> {
        let mut pcm = vec![0.; 250];
        pcm.extend([0.2; 200]);
        pcm.extend([0.; 100]);
        pcm.extend([0.2; 1530]);
        pcm.extend([0.; 28]);
        for width in 1..=10 {
            let mut stream = Utterances::open(POLICY, 100, 1500)?;
            let mut events = vec![];
            for packet in pcm.chunks(width).chain([&[][..]]) {
                if let Some(e) = stream.push(packet)? {
                    assert_eq!(e.audio, &pcm[e.start as usize..][..e.audio.len()]);
                    events.push((e.start, e.end, e.audio.len(), e.is_final));
                }
            }
            assert_eq!(
                events,
                [
                    (250, 450, 200, false),
                    (250, 530, 215, true),
                    (550, 750, 200, false),
                    (550, 1050, 500, false),
                    (550, 1550, 1000, false),
                    (550, 2050, 1500, true),
                    (2050, 2108, 45, true),
                ]
            );
            assert!(stream.push(&[])?.is_none());
            assert!(stream.push(&[0.2]).is_err());
        }
        Ok(())
    }

    #[test]
    fn invalid_admission_and_packet_cannot_advance_clock() -> Result<()> {
        assert!(Utterances::open(POLICY, 101, 1500).is_err());
        assert!(Utterances::open(POLICY, 100, 1499).is_err());
        let mut stream = Utterances::open(POLICY, 100, 1500)?;
        stream.push(&[0.2; 10])?;
        assert!(stream.push(&[f32::NAN]).is_err());
        assert!(stream.push(&[0.; 11]).is_err());
        stream.push(&[0.2; 10])?;
        stream.push(&[0.2; 10])?;
        stream.push(&[0.2; 1])?;
        let event = stream.push(&[])?.unwrap();
        assert_eq!((event.start, event.end, event.audio.len()), (0, 31, 31));
        Ok(())
    }
}
