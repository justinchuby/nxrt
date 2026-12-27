use super::*;
use nxrt_mobius::{models::soft_patch_tokens::SoftPatchTokens, nn::Linear};

const NAMESPACE: &str = "visual_tokenizer.head.";
pub(super) const KEYS: [&str; 3] = [
    "visual_tokenizer.head.0.weight",
    "visual_tokenizer.head.1.weight",
    "visual_tokenizer.head.1.bias",
];
pub(super) const RESERVED_INDICATORS: NonZeroUsize = NonZeroUsize::new(4).unwrap();

/// Import the published Transformers parent's visual tokenizer head. The
/// input is the last block's pre-normalization rows in processor order.
pub fn import_ovis25_transformers_visual_tokenizer_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 visual tokenization does not use a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (cfg, declared) = standalone::read_published_vision(&bytes)?;
    let geometry = TokenizerGeometry::published(&cfg)?;
    let source = open_component_weights(directory, NAMESPACE, &KEYS, admission.clone())?;
    let graph = geometry
        .bind_declared(&source, declared)?
        .build(options.graph_limits)
        .context("build the Transformers Ovis2.5 visual tokenizer head")?;
    bind_graph(
        "ovis25_transformers_visual_tokens",
        graph,
        &source,
        admission,
    )
}

/// Import the original soft visual-token head. Feed the last encoder block's
/// pre-normalization patch rows in processor order, grouped by `hidden_stride`.
pub fn import_ovis25_visual_tokenizer_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 visual tokenization does not use a text context_limit; omit it"
    );
    let cfg = Parent::read(directory)?;
    let geometry = TokenizerGeometry::read(&cfg)?;
    let source = open_component_weights(directory, NAMESPACE, &KEYS, admission.clone())?;
    let model = geometry.bind(&cfg, &source)?;
    let graph = model
        .build(options.graph_limits)
        .context("build the Ovis2.5 soft visual tokenizer head")?;
    bind_graph("ovis25_visual_tokens", graph, &source, admission)
}

pub(super) struct TokenizerGeometry {
    hidden: NonZeroUsize,
    group: NonZeroUsize,
    wide: usize,
    active: usize,
    reserved: NonZeroUsize,
}

impl TokenizerGeometry {
    pub(super) fn published(cfg: &StandaloneVision) -> Result<Self> {
        Self::new(
            cfg.width(),
            cfg.merge(),
            cfg.vocab_size.map_or(65536, NonZeroUsize::get),
            cfg.num_visual_indicator_tokens
                .unwrap_or(RESERVED_INDICATORS),
        )
    }
    pub(super) fn read(cfg: &Parent) -> Result<Self> {
        let vision = &cfg.vit_config;
        let merge = vision.hidden_stride.context("missing Ovis2.5 vit_config.hidden_stride; restore the original tokenizer merge geometry")?.get();
        let vocab = cfg
            .visual_vocab_size
            .context(
                "missing Ovis2.5 visual_vocab_size; restore the original tokenizer vocabulary",
            )?
            .get();
        Self::new(vision.hidden_size.get(), merge, vocab, RESERVED_INDICATORS)
    }

    fn new(hidden: usize, merge: usize, vocab: usize, reserved: NonZeroUsize) -> Result<Self> {
        let group = merge
            .checked_mul(merge)
            .and_then(NonZeroUsize::new)
            .context(
                "Ovis2.5 hidden_stride squared overflows; restore original tokenizer geometry",
            )?;
        let hidden =
            NonZeroUsize::new(hidden).context("Ovis2.5 tokenizer hidden size must be positive")?;
        let wide = hidden.get().checked_mul(group.get()).filter(|&w| i64::try_from(w).is_ok())
        .context("Ovis2.5 grouped tokenizer width must fit Int64; restore original hidden_size and hidden_stride")?;
        let active = vocab
            .checked_sub(reserved.get())
            .filter(|&n| n > 0 && i64::try_from(vocab).is_ok())
            .context(
                "Ovis2.5 visual vocabulary must fit Int64 and exceed its reserved indicator lanes",
            )?;
        Ok(Self {
            hidden,
            group,
            wide,
            active,
            reserved,
        })
    }
    pub(super) fn bind(
        &self,
        cfg: &Parent,
        source: &nxrt_loader::AdmittedSafeTensors,
    ) -> Result<SoftPatchTokens> {
        self.bind_declared(source, cfg.dtype()?)
    }

    pub(super) fn bind_declared(
        &self,
        source: &AdmittedSafeTensors,
        declared: Option<DataType>,
    ) -> Result<SoftPatchTokens> {
        let Self {
            hidden,
            group,
            wide,
            active,
            reserved,
        } = *self;
        let mut roles = Roles::in_namespace(source, NAMESPACE, "0.weight", declared)?;
        let model = SoftPatchTokens {
            hidden,
            group,
            reserved,
            projection: Linear::new(
                roles.take_parameter("0.weight", &[active, wide])?,
                None,
                DataType::Float32,
            )?,
            scale: roles.take_parameter("1.weight", &[active])?,
            bias: roles.take_parameter("1.bias", &[active])?,
            epsilon: 1e-5,
            dtype: roles.dtype,
        };
        ensure!(
            roles.source.is_empty(),
            "unexpected Ovis2.5 tokenizer tensor {:?}; restore original biasless projection and affine LayerNorm",
            roles.source.keys().next()
        );
        Ok(model)
    }
}
