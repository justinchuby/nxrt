//! Request-local token generation over a tensor program. The program owns
//! numerical computation. Only the driver advances the consumed history.
use super::*;
use nxrt_model_io::{TokenizationOptions, Tokenizer, program::Product};
use serde::Deserialize;

pub(super) const CONTRACT: &str = "pkg.nxrt.text.generate@1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    tokenizer: String,
    add_special: bool,
    parse_special: bool,
    ids: String,
    mask: Option<String>,
    positions: Option<String>,
    logits: String,
    feedback: String,
    max_rows: usize,
    vocab_size: usize,
    stop_ids: Vec<u32>,
    sampling: serde_json::Value,
}
struct History {
    dtype: DataType,
    shape: Vec<usize>,
    axis: usize,
}
struct Binding {
    entry: String,
    ports: Parameters,
    history: Names<History>,
}

pub(super) fn support(view: &Interface, programs: &Names<Program>) -> Outcome<()> {
    Binding::new(view, programs)
        .map(|_| ())
        .map_err(|e| Issue::Unavailable(format!("{e:#}")))
}

impl Binding {
    fn new(view: &Interface, programs: &Names<Program>) -> Result<Self> {
        ensure!(
            view.contract.as_deref() == Some(CONTRACT)
                && view.programs.is_none()
                && view.inputs.is_none()
                && view.outputs.is_none(),
            "bind one generation program with explicit parameter ports"
        );
        let entry = view.program.as_ref().context("supply a logits program")?;
        let p = programs.get(entry).context("unknown logits program")?;
        let b: Parameters = serde_json::from_value(serde_json::to_value(&view.parameters)?)
            .context("generation parameters")?;
        ensure!(
            b.feedback == "matching_zero"
                && (1..=i64::MAX as usize).contains(&b.max_rows)
                && (1..=u32::MAX as usize).contains(&b.vocab_size),
            "use matching_zero with positive max_rows and vocab_size"
        );
        ensure!(
            b.sampling.is_object() && b.stop_ids.iter().all(|id| (*id as usize) < b.vocab_size),
            "declare sampling policy and in-range stop_ids"
        );
        crate::processors::policy::validate_policy(&b.sampling, &b.stop_ids)?;
        let mut direct = std::collections::BTreeSet::new();
        let ids = &p.inputs.get(&b.ids).context("missing token IDs")?.shape;
        let mut mask = None;
        for k in std::iter::once(&b.ids).chain(&b.positions).chain(&b.mask) {
            let x = p
                .inputs
                .get(k)
                .with_context(|| format!("missing input {k}"))?;
            ensure!(
                direct.insert(k)
                    && !p.outputs.contains_key(k)
                    && x.default.is_none()
                    && x.dtype == Dtype::Int64
                    && matches!(
                        x.shape.as_slice(),
                        [Dim::Fixed(1) | Dim::Symbol(_), Dim::Symbol(_)]
                    ),
                "{k}: bind a distinct required int64 [1,sequence] port"
            );
            ensure!(
                x.shape[0] == ids[0] && x.shape[0] != x.shape[1],
                "{k}: incompatible batch axis"
            );
            if b.mask.as_ref() == Some(k) {
                mask = Some(&x.shape[1]);
            } else {
                ensure!(x.shape[1] == ids[1], "{k}: align positions with IDs");
            }
        }
        let out = p.outputs.get(&b.logits).context("missing logits output")?;
        ensure!(
            out.dtype == Dtype::Float32
                && matches!(out.shape.as_slice(),[batch,n,Dim::Fixed(v)] if batch==&ids[0] && (n==&ids[1]||n==&Dim::Fixed(1)) && *v==b.vocab_size as u64),
            "bind float32 logits [1,sequence,vocab_size] or [1,1,vocab_size]"
        );
        ensure!(
            p.outputs
                .values()
                .all(|o| !o.optional && o.family == Family::Materialized)
                && p.publication == Publication::CommitOnly,
            "generation requires committed materialized outputs"
        );
        let mut history = Names::new();
        for (name, input) in &p.inputs {
            if direct.contains(name) {
                continue;
            }
            let next = p
                .outputs
                .get(name)
                .with_context(|| format!("missing matching_zero output {name}"))?;
            ensure!(
                name != &b.logits
                    && input.default.is_none()
                    && input.dtype == next.dtype
                    && input.shape.len() == next.shape.len(),
                "{name}: incompatible feedback ports"
            );
            let dtype = match input.dtype {
                Dtype::Float32 => DataType::Float32,
                Dtype::Float16 => DataType::Float16,
                Dtype::Bfloat16 => DataType::BFloat16,
                Dtype::Int64 => DataType::Int64,
                Dtype::Int8 => DataType::Int8,
                Dtype::Uint8 => DataType::Uint8,
                _ => bail!("{name}: unsupported feedback dtype {:?}", input.dtype),
            };
            let mut axis = None;
            let mut shape = vec![];
            for (i, (a, z)) in input.shape.iter().zip(&next.shape).enumerate() {
                shape.push(match (a, z) {
                    (Dim::Fixed(n), _) if a == z && *n > 0 => usize::try_from(*n)?,
                    (_, _) if a == z && a == &ids[0] => 1,
                    (Dim::Symbol(_), Dim::Symbol(_))
                        if a != z
                            && !ids.contains(a)
                            && !ids.contains(z)
                            && axis.is_none()
                            && mask.is_none_or(|m| m == z) =>
                    {
                        axis = Some(i);
                        0
                    }
                    _ => bail!("{name}: ambiguous matching_zero extent at axis {i}"),
                });
            }
            history.insert(
                name.clone(),
                History {
                    dtype,
                    shape,
                    axis: axis.context("matching_zero requires one growing axis")?,
                },
            );
        }
        if history.is_empty() {
            ensure!(
                mask.is_none_or(|m| m == &ids[1]),
                "uncached mask must cover the prompt"
            );
        } else {
            feedback::validate_successors(p, history.keys().map(|k| (k, k)))?;
        }
        Ok(Self {
            entry: entry.clone(),
            ports: b,
            history,
        })
    }
}

/// One prepared generation interface. Every request starts from empty history.
pub struct TextGenerator {
    binding: Binding,
    runtime: ProgramRuntime,
    tokenizer: Tokenizer,
    key: String,
}
#[derive(Debug, PartialEq, Eq)]
pub struct GeneratedTokens {
    /// Selected IDs including the terminating ID, if any.
    pub selected: Vec<u32>,
    pub stopped: bool,
    /// Prompt plus selected IDs already fed back to the graph.
    pub consumed: usize,
}

impl TextGenerator {
    pub fn from_product(
        product: &Product,
        key: &str,
        resources: &nxrt_session::SessionResources,
        allocator: HostTensorAllocator,
    ) -> Result<Self> {
        let resolved = product
            .metadata()
            .context("supply a generation declaration")?;
        let doc = resolved.declaration().document();
        let view = doc
            .interfaces
            .get(key)
            .with_context(|| format!("unknown interface {key}"))?;
        let binding =
            Binding::new(view, &doc.programs).with_context(|| format!("interfaces.{key}"))?;
        for id in &resolved.program(&binding.entry)?.components {
            let (name, sig) = &resolved.components()[id.0];
            let sig = sig.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
            ensure!(
                matches!(doc.components[name], Component::Graph { .. })
                    && sig.effects.is_empty()
                    && sig.state_inputs.is_empty(),
                "components.{name}: generation requires tensor-only graphs without effects"
            );
        }
        let path = &binding.ports.tokenizer;
        let source = product
            .assets()
            .get(path)
            .with_context(|| format!("include tokenizer {path}"))?;
        let tokenizer = Tokenizer::from_json_bytes(source.as_slice(), path)?;
        let runtime = ProgramRuntime::from_product(
            product,
            &[&binding.entry],
            resources,
            &Names::new(),
            Names::new(),
            allocator,
        )?;
        Ok(Self {
            runtime,
            tokenizer,
            binding,
            key: key.into(),
        })
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let p = &self.binding.ports;
        Ok(self.tokenizer.encode_with_options(
            text,
            TokenizationOptions {
                add_special: p.add_special,
                parse_special: p.parse_special,
            },
        )?)
    }

    /// Execute up to limit selections. No partial result escapes on failure.
    /// The byte and instruction budget applies independently to each graph call.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        limit: usize,
        request: SelectionRequest,
        scope: crate::ProcessorAllocationScope,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<GeneratedTokens> {
        let b = &self.binding.ports;
        ensure!(
            !prompt.is_empty()
                && limit > 0
                && prompt
                    .len()
                    .checked_add(limit - 1)
                    .is_some_and(|n| n <= b.max_rows),
            "supply a nonempty prompt and positive generation limit within {} consumed rows",
            b.max_rows
        );
        ensure!(
            prompt.iter().all(|&id| (id as usize) < b.vocab_size
                && self.tokenizer.token_id_inventory().contains(id)),
            "prompt contains an undefined token"
        );
        let view = &self.runtime.resolved.declaration().document().interfaces[&self.key];
        ensure!(!cancelled(), "generation cancelled");
        let mut scores =
            scope.allocate::<f32>(b.vocab_size, crate::ProcessorAllocationRole::Scratch)?;
        let mut selector = TokenSelector::bind(&self.key, view, &self.tokenizer, request, scope)?;
        let mut carry = Names::new();
        for (k, x) in &self.binding.history {
            carry.insert(
                k.clone(),
                Arc::new(self.runtime.allocator.zeros(x.dtype, x.shape.clone())?),
            );
        }
        let mut result = GeneratedTokens {
            selected: vec![],
            consumed: 0,
            stopped: false,
        };
        for step in 0..limit {
            ensure!(!cancelled(), "generation cancelled");
            let rows = prompt.len() + step;
            let start = if carry.is_empty() { 0 } else { result.consumed };
            let n = rows - start;
            let mut feeds = std::mem::take(&mut carry);
            let mut admission = budget;
            let mut input =
                |key: &str, len: usize, values: &mut dyn Iterator<Item = i64>| -> Result<()> {
                    admission.charge(len.checked_mul(8).context("sequence byte overflow")?)?;
                    let mut t = self
                        .runtime
                        .allocator
                        .zeros(DataType::Int64, vec![1, len])?;
                    for (dest, v) in t.unique_host_bytes_mut()?.chunks_exact_mut(8).zip(values) {
                        dest.copy_from_slice(&v.to_ne_bytes());
                    }
                    feeds.insert(key.into(), Arc::new(t));
                    Ok(())
                };
            let mut ids = prompt
                .iter()
                .chain(&result.selected)
                .skip(start)
                .map(|&x| i64::from(x));
            input(&b.ids, n, &mut ids)?;
            if let Some(k) = &b.positions {
                input(k, n, &mut (start as i64..rows as i64))?;
            }
            if let Some(k) = &b.mask {
                input(k, rows, &mut std::iter::repeat(1))?;
            }
            let mut values = self
                .runtime
                .execute(&self.binding.entry, None, feeds, budget, cancelled, None)?
                .values;
            for (key, h) in &self.binding.history {
                let next = values.remove(key).context("missing feedback result")?;
                ensure!(
                    next.shape[h.axis] == rows,
                    "{key}: feedback must grow to {rows} consumed rows"
                );
                carry.insert(key.clone(), next);
            }
            let logits = values.get(&b.logits).context("missing logits")?;
            let data = logits
                .try_as_slice_f32()
                .context("provide host-readable float32 logits")?;
            scores
                .as_mut_slice()
                .copy_from_slice(&data[data.len() - b.vocab_size..]);
            let text = if selector.needs_text() {
                self.tokenizer.decode(&result.selected)?
            } else {
                String::new()
            };
            let context = crate::ProcessorContext {
                prompt_tokens: prompt,
                generated_tokens: &result.selected,
                generated_text: &text,
                step,
            };
            let (token, stop) = selector.select(scores.as_mut_slice(), &context)?;
            ensure!(!cancelled(), "generation cancelled");
            result.consumed = rows;
            result.selected.push(token);
            result.stopped = stop;
            if stop {
                break;
            }
        }
        Ok(result)
    }
}
