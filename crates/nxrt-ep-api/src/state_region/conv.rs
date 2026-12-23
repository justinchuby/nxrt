//! Borrow a synchronous raw-history ring without exposing its write cursor to an EP.
use super::*;
use nxrt_ir::state::ConvRegion;

/// Contiguous FP32 [B,C,L], [C,1,K] and optional [C] in schema order.
#[derive(Clone, Copy)]
pub struct ConvChunk<'a> {
    pub input: &'a [f32],
    pub weights: &'a [f32],
    pub bias: Option<&'a [f32]>,
}

/// Logical samples in chronological order, split at most once per row.
pub struct ConvRow<'a> {
    pub past: [&'a [f32]; 2],
    pub input: &'a [f32],
    pub weights: &'a [f32],
    pub bias: f32,
}

/// A frozen [B,C,H] ring and one proposed chunk. The history transition
/// depends only on the raw samples. No kernel can mutate or publish it.
#[derive(Clone, Copy)]
pub struct ConvDispatch<'a> {
    region: &'a ConvRegion,
    chunk: ConvChunk<'a>,
    history: &'a [f32],
    oldest: usize,
    length: usize,
}

impl<'a> ConvDispatch<'a> {
    /// All rows share an oldest-sample offset. Use zero for chronological
    /// storage, including the empty history of a width-one filter.
    pub fn bind(
        region: &'a ConvRegion,
        chunk: ConvChunk<'a>,
        history: &'a [f32],
        oldest: usize,
    ) -> Result<Self> {
        let rows = region.batch() * region.channels();
        let h = region.history();
        let length = chunk.input.len() / rows;
        let weights = region.channels() * region.kernel();
        let bias = region.has_bias().then_some(region.channels());
        if !chunk.input.len().is_multiple_of(rows)
            || region.length().is_some_and(|n| n != length)
            || chunk.weights.len() != weights
            || chunk.bias.map(<[f32]>::len) != bias
            || history.len() != rows * h
            || oldest >= h.max(1)
        {
            return Err(EpError::KernelFailed(format!(
                "CausalConvWithState expected {rows} input rows (fixed length {:?}), {weights} weights, bias {bias:?}, {rows} history rows of width {h} with oldest < {}. Got {} input, {} weights, bias {:?}, {} history elements and oldest {oldest}. Bind contiguous FP32 ports in schema order",
                region.length(),
                h.max(1),
                chunk.input.len(),
                chunk.weights.len(),
                chunk.bias.map(<[f32]>::len),
                history.len()
            )));
        }
        Ok(Self {
            region,
            chunk,
            history,
            oldest,
            length,
        })
    }

    pub fn region(&self) -> &ConvRegion {
        self.region
    }

    /// Borrow the validated dense signal and parameter ports for one dispatch.
    pub fn chunk(&self) -> ConvChunk<'a> {
        self.chunk
    }

    /// Borrow chronological [B,C,H] when available. For a wrapped ring,
    /// use the ordered spans from `rows` without observing a physical cursor.
    pub fn contiguous_history(&self) -> Option<&'a [f32]> {
        (self.oldest == 0).then_some(self.history)
    }

    pub fn length(&self) -> usize {
        self.length
    }

    pub fn rows(&self) -> impl ExactSizeIterator<Item = ConvRow<'a>> + '_ {
        let (c, k, h, n) = (
            self.region.channels(),
            self.region.kernel(),
            self.region.history(),
            self.length,
        );
        (0..self.region.batch() * c).map(move |i| {
            let channel = i % c;
            let (last, first) = self.history[i * h..(i + 1) * h].split_at(self.oldest);
            ConvRow {
                past: [first, last],
                input: &self.chunk.input[i * n..(i + 1) * n],
                weights: &self.chunk.weights[channel * k..(channel + 1) * k],
                bias: self.chunk.bias.map_or(0., |b| b[channel]),
            }
        })
    }

    /// Logical present in [B,C,H] order, with up to three borrowed spans
    /// per row. Stage into the caller's own candidate before publication.
    /// A prefix excludes all later samples, even after multiple wraps.
    pub fn history_after(
        &self,
        accepted: usize,
    ) -> Result<impl ExactSizeIterator<Item = [&'a [f32]; 3]> + '_> {
        if accepted > self.length {
            return Err(EpError::KernelFailed(format!(
                "CausalConvWithState cannot accept {accepted} samples from a chunk of {}, choose a valid prefix",
                self.length
            )));
        }
        let h = self.region.history();
        Ok(self.rows().map(move |row| {
            let [a, b] = row.past;
            [
                &a[accepted.min(a.len())..],
                &b[accepted.saturating_sub(a.len()).min(b.len())..],
                &row.input[accepted.saturating_sub(h)..accepted],
            ]
        }))
    }
}

impl StateRegion for ConvRegion {
    type Invocation<'a> = ConvDispatch<'a>;
    type Completion = Vec<f32>;
    const PROFILE: &'static str = "ai.onnx/29/causal-conv-f32-sync";
    fn nodes(&self) -> &[NodeId] {
        self.nodes()
    }
    fn compiler(ep: &dyn ExecutionProvider) -> Option<&dyn StateCompiler<Self>> {
        ep.conv_chunk_compiler()
    }
    fn source<'a>(call: &'a ConvDispatch<'_>) -> &'a Self {
        call.region()
    }
    fn validate_completion(call: &ConvDispatch<'_>, result: &Self::Completion) -> Result<()> {
        if result.len() != call.chunk.input.len() {
            return Err(EpError::KernelFailed(format!(
                "CausalConvWithState returned {} values for {} inputs, discard this incomplete candidate",
                result.len(),
                call.chunk.input.len()
            )));
        }
        Ok(())
    }
}
