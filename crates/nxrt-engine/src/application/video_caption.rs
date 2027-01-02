//! Ordered one-frame turns. The package owns temporal context and segmentation.
//! Dropping the handle cancels the sequence without publishing an unfinished draft.
use super::{ApplicationIo, Input, TensorExecutor, TensorModel};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::DataType;
use nxrt_metadata::{TensorDimension::Fixed, application::Port};
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};

pub const ID: &str = "pkg.nxrt.video_caption";
pub(super) const CONTRACT: &str = "pkg.nxrt.video_caption@1";

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Languages {
    pub source: String,
    pub target: String,
}

#[derive(Debug, Serialize)]
pub struct VideoInterface {
    pub rgb: Port,
    pub languages: Languages,
    pub max_text_bytes: usize,
}

impl VideoInterface {
    pub(super) fn read(
        parameters: Option<&nxrt_metadata::program::Parameters>,
        io: &ApplicationIo,
    ) -> Result<Self> {
        let languages: Languages = serde_json::from_value(serde_json::to_value(parameters)?)
            .context("declare source and target language tags for video captions")?;
        ensure!(
            !languages.source.trim().is_empty() && !languages.target.trim().is_empty(),
            "provide nonempty source and target language tags"
        );
        let required = |key: &str| match io.inputs.get(key) {
            Some(Input::Tensor {
                port,
                required: true,
                ..
            }) => Ok(port),
            _ => bail!("declare required video input {key}"),
        };
        let rgb = required("rgb")?;
        let clock = required("clock")?;
        ensure!(
            io.inputs.len() == 2
                && rgb.dtype == "uint8"
                && matches!(rgb.shape.as_slice(),
            [Fixed(1),h,w,Fixed(3)] if *h != Fixed(0) && *w != Fixed(0))
                && clock.dtype == "int64"
                && clock.shape == [Fixed(2)],
            "video captions need only uint8 rgb [1,H,W,3] and int64 clock [2]"
        );
        let event = io
            .outputs
            .get("event")
            .context("declare video event output")?;
        let text = io
            .outputs
            .get("text")
            .context("declare video text output")?;
        ensure!(
            io.outputs.len() == 2
                && event.dtype == "int64"
                && event.shape == [Fixed(4)]
                && text.dtype == "uint8",
            "return only int64 event [4] and uint8 text [capacity]"
        );
        let [Fixed(n)] = text.shape.as_slice() else {
            bail!("set a fixed text byte capacity")
        };
        ensure!(*n > 0, "set a positive text byte capacity");
        Ok(Self {
            rgb: rgb.clone(),
            languages,
            max_text_bytes: usize::try_from(*n)?,
        })
    }
}

#[derive(Debug, PartialEq)]
pub enum Update {
    Idle,
    Retract,
    Draft {
        start_us: i64,
        end_us: i64,
        text: String,
    },
    Commit {
        start_us: i64,
        end_us: i64,
        text: String,
    },
}

#[derive(Default)]
struct Timeline {
    first: Option<i64>,
    last: Option<i64>,
    committed: Option<i64>,
    draft: bool,
    closed: bool,
}

impl Timeline {
    fn admit(&self, time: i64) -> Result<()> {
        ensure!(
            !self.closed,
            "video stream ended or failed; prepare a fresh caption model"
        );
        ensure!(
            time >= 0 && self.last.is_none_or(|prev| time > prev),
            "capture time {time} us must be nonnegative and strictly increasing after {:?}",
            self.last
        );
        Ok(())
    }

    fn publish(
        &mut self,
        time: i64,
        last: bool,
        [kind, start, end, n]: [i64; 4],
        bytes: &[u8],
    ) -> Result<Update> {
        let first = self.first.unwrap_or(time);
        let update = match kind {
            0 | 3 => {
                ensure!(
                    [start, end, n] == [0; 3],
                    "idle and retract events require zero interval and byte count"
                );
                if kind == 3 {
                    ensure!(self.draft, "cannot retract without an open draft");
                    Update::Retract
                } else {
                    ensure!(
                        !last || !self.draft,
                        "commit or retract the draft on the final frame"
                    );
                    Update::Idle
                }
            }
            1 | 2 => {
                ensure!(
                    start >= self.committed.unwrap_or(first) && start <= end && end <= time,
                    "caption [{start},{end}] us must follow committed text and stay within observed capture times"
                );
                let text = bytes
                    .get(..usize::try_from(n).context("negative caption byte length")?)
                    .context("caption length exceeds text capacity")?;
                let text = std::str::from_utf8(text).context("return a complete UTF-8 subtitle")?;
                ensure!(
                    !text.trim().is_empty(),
                    "use idle or retract for empty subtitles"
                );
                if kind == 1 {
                    ensure!(!last, "cannot leave a draft at end of video");
                    Update::Draft {
                        start_us: start,
                        end_us: end,
                        text: text.to_owned(),
                    }
                } else {
                    Update::Commit {
                        start_us: start,
                        end_us: end,
                        text: text.to_owned(),
                    }
                }
            }
            _ => bail!("unknown caption event {kind}; use 0 idle, 1 draft, 2 commit or 3 retract"),
        };
        self.first = Some(first);
        self.last = Some(time);
        if kind != 0 {
            self.draft = kind == 1;
        }
        if kind == 2 {
            self.committed = Some(end);
        }
        self.closed = last;
        Ok(update)
    }
}

pub struct VideoModel {
    model: TensorModel,
    io: VideoInterface,
    timeline: Timeline,
    dimensions: Option<[usize; 2]>,
}

impl VideoModel {
    pub(super) fn new(model: TensorModel, io: VideoInterface) -> Self {
        Self {
            model,
            io,
            timeline: Timeline::default(),
            dimensions: None,
        }
    }
    pub fn interface(&self) -> &VideoInterface {
        &self.io
    }

    /// Supply the last real frame with final_frame set. Drop this model to cancel.
    pub fn push(&mut self, rgb: &Tensor, capture_us: i64, final_frame: bool) -> Result<Update> {
        let clock = Tensor::from_i64(&[2], &[capture_us, i64::from(final_frame)])?;
        Ok(self.step(rgb, &clock)?.1)
    }

    fn step(&mut self, rgb: &Tensor, clock: &Tensor) -> Result<(Vec<Tensor>, Update)> {
        ensure!(
            clock.dtype == DataType::Int64 && clock.shape == [2],
            "send int64 clock [capture_us, final_flag]"
        );
        let [time, last] = words(clock)?;
        self.timeline.admit(time)?;
        ensure!(matches!(last, 0 | 1), "set final_flag to 0 or 1");
        ensure!(
            rgb.dtype == DataType::Uint8
                && matches!(rgb.shape.as_slice(),[1,h,w,3] if *h>0 && *w>0),
            "send an upright unmirrored uint8 RGB frame [1,H,W,3]"
        );
        let dims = [rgb.shape[1], rgb.shape[2]];
        ensure!(
            self.dimensions.is_none_or(|previous| previous == dims),
            "frame size changed; prepare a new stream"
        );
        // The workflow may have advanced its private state before output validation.
        // Only a completely valid turn can reopen this handle.
        self.timeline.closed = true;
        let result = self
            .model
            .run(&[("rgb", rgb), ("clock", clock)], &["event", "text"])?;
        let [event, text] = result.as_slice() else {
            bail!("missing video event or text")
        };
        let header = words(event)?;
        let update = self
            .timeline
            .publish(time, last == 1, header, text.try_as_host_bytes()?)?;
        self.dimensions = Some(dims);
        Ok((result, update))
    }
}

fn words<const N: usize>(tensor: &Tensor) -> Result<[i64; N]> {
    let (words, tail) = tensor.try_as_host_bytes()?.as_chunks::<8>();
    ensure!(
        tail.is_empty() && words.len() == N,
        "expected {N} int64 video fields"
    );
    Ok(std::array::from_fn(|i| i64::from_le_bytes(words[i])))
}

impl TensorExecutor for VideoModel {
    fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        let ([("rgb", rgb), ("clock", clock)] | [("clock", clock), ("rgb", rgb)]) = inputs else {
            bail!("send one rgb and one clock tensor")
        };
        ensure!(
            outputs == ["event", "text"],
            "request event then text for video captions"
        );
        Ok(self.step(rgb, clock)?.0)
    }
}
