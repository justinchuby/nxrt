//! Stage encoded raw audio under the same budget until the program commits.
use super::*;
use crate::pipeline::program::{RevisionId, RevisionSink, Update};
use anyhow::{Result, ensure};
use nxrt_metadata::program::Mode;

/// A committed PCM payload. Its Host admission follows the bytes through
/// the transport and is released when the final consumer drops the window.
pub struct PcmWindow {
    bytes: Vec<u8>,
    _admission: crate::ProcessorExternalAdmission,
}
impl AsRef<[u8]> for PcmWindow {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

struct Windows<'a> {
    binding: &'a ProgramAudio,
    scope: &'a crate::ProcessorAllocationScope,
    remaining: usize,
    pending: Vec<PcmWindow>,
    ready: Option<Vec<PcmWindow>>,
}
impl RevisionSink for Windows<'_> {
    fn begin(&mut self, _: RevisionId) -> Result<()> {
        Ok(())
    }
    fn stage(&mut self, update: Update<'_>) -> Result<()> {
        let f = self.binding.format();
        if update.stream != f.output {
            return Ok(());
        }
        if update.mode == Mode::Finalize {
            return Ok(());
        }
        let tensor = update.value.context("audio revision needs a waveform")?;
        let channels = usize::from(f.channels.get());
        let [1, c, frames] = tensor.shape.as_slice() else {
            bail!(
                "outputs.{}: supply [1,{channels},samples], got {:?}",
                f.output,
                tensor.shape
            )
        };
        ensure!(
            *c == channels,
            "outputs.{}: expected {channels} channels, got {c}",
            f.output
        );
        if update.mode == Mode::Replace {
            ensure!(
                *frames == 0,
                "outputs.{}: start with zero samples",
                f.output
            );
            return Ok(());
        }
        ensure!(
            update.mode == Mode::Append && update.axis == Some(2),
            "outputs.{}: append along sample axis 2",
            f.output
        );
        if *frames == 0 {
            return Ok(());
        }
        let len = self.binding.encoded_len(*frames)?;
        ensure!(
            len <= self.remaining,
            "outputs.{}: PCM window needs {len} bytes, {} remain in the response budget",
            f.output,
            self.remaining
        );
        self.pending
            .try_reserve(1)
            .context("reserve PCM window descriptor")?;
        let admission = self
            .scope
            .reserve_external(len.try_into()?, crate::ProcessorAllocationRole::Output)?;
        let bytes = self.binding.encode(
            channels,
            tensor
                .try_as_slice_f32()
                .context("supply host float32 audio samples")?,
            len,
        )?;
        ensure!(
            bytes.len() == len && bytes.capacity() == len,
            "outputs.{}: encoded PCM size disagrees with its format",
            f.output
        );
        self.pending.push(PcmWindow {
            bytes,
            _admission: admission,
        });
        self.remaining -= len;
        Ok(())
    }
    fn abort(&mut self, _: RevisionId) {
        self.pending.clear();
    }
    fn commit(&mut self, _: RevisionId) {
        self.ready = Some(std::mem::take(&mut self.pending));
    }
}

impl ProgramAudio {
    pub(crate) fn commit_windows(
        &self,
        scope: &crate::ProcessorAllocationScope,
        limit: usize,
        execute: impl FnOnce(&mut dyn RevisionSink) -> Result<()>,
    ) -> Result<(AudioStreamFormat, Vec<PcmWindow>)> {
        let f = self.format();
        ensure!(
            f.delivery == MediaDelivery::Streaming,
            "select a streaming audio interface"
        );
        let channels = f.channels.get();
        let sample_rate_hz = f.sample_rate_hz.get();
        let format = AudioStreamFormat {
            channels,
            sample_rate_hz,
            content_type: self.output_format().content_type(sample_rate_hz, channels),
        };
        let mut windows = Windows {
            binding: self,
            scope,
            remaining: limit,
            pending: Vec::new(),
            ready: None,
        };
        execute(&mut windows)?;
        Ok((
            format,
            windows
                .ready
                .context("program completed without committing its PCM revisions")?,
        ))
    }
}
