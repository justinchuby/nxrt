//! Blockwise gated delta recurrence. Only a single [B,H,K,V] state
//! crosses each block boundary. No per-token state trajectory is built.
use super::*;
use nxrt_ir::linear_attention::{Heads, gate_error};

const BLOCK: usize = 32;

impl Compiler<'_> {
    pub(super) fn linear_attention(&mut self, n: &Node, live: &HashSet<ValueId>) -> Result<()> {
        let g = self.g;
        let version = g
            .effective_opset(n)
            .ok_or("missing LinearAttention opset")?;
        let &[Some(out), Some(present)] = n.outputs() else {
            return Err("expected output and present_state, without a trajectory".into());
        };
        if version < 27
            || !(3..=6).contains(&n.inputs().len())
            || n.attributes.keys().any(|a| {
                !matches!(
                    a.as_str(),
                    "q_num_heads" | "kv_num_heads" | "v_num_heads" | "update_rule" | "scale"
                )
            })
            || n.input_values()
                .any(|id| g.value(id).dtype() != DataType::Float32)
        {
            return Err(
                "expected opset 27+ FP32 packed inputs and standard LinearAttention attributes"
                    .into(),
            );
        }
        let heads = Heads::from_node(n, Some(version))?;
        let h = heads.state;
        if heads.query != h || heads.key != h {
            return Err(
                "ANE linear recurrence requires equal query, key and value head counts".into(),
            );
        }
        let optional = |i| n.inputs().get(i).copied().flatten();
        let rule = n
            .attr("update_rule")
            .map_or(Some("gated_delta"), |a| a.as_str())
            .ok_or("expected string update_rule")?;
        if let Some(e) = gate_error(rule, optional(4).is_some(), optional(5).is_some()) {
            return Err(e.into());
        }
        let [batch, seq, width] = dims(g, input(n, 0)?)?[..] else {
            return Err("expected packed [batch,sequence,hidden] queries".into());
        };
        let [vb, vs, values] = dims(g, input(n, 2)?)?[..] else {
            return Err("expected packed values".into());
        };
        if (vb, vs) != (batch, seq)
            || dims(g, input(n, 1)?)? != [batch, seq, width]
            || !width.is_multiple_of(h)
            || !values.is_multiple_of(h)
            || dims(g, out)? != [batch, seq, values]
        {
            return Err("expected matching packed Q/K widths, token counts and V/output widths divisible by heads".into());
        }
        let (dk, dv) = (width / h, values / h);
        let state_shape = [batch, h, dk, dv];
        if dims(g, present)? != state_shape || seq > 4096 {
            return Err("expected [B,H,K,V] state and at most 4096 tokens per ANE program".into());
        }
        let mut scale = n
            .attr("scale")
            .map_or(Some(0.), |a| a.as_float())
            .ok_or("expected float scale")?;
        if scale == 0. {
            scale = 1. / (dk as f32).sqrt();
        }
        if !f16::from_f32(scale).is_finite() || f16::from_f32(scale) == f16::ZERO {
            return Err("expected finite nonzero FP16 scale".into());
        }
        let mut operand = |slot| -> Result<Option<Tensor>> {
            let Some(id) = optional(slot) else {
                return Ok(None);
            };
            let x = self.value(id)?;
            if x.shape() != dims(g, id)? {
                return Err("expected untiled LinearAttention operands".into());
            }
            Ok(Some(x))
        };
        let q = operand(0)?.ok_or("missing query")?;
        let k = operand(1)?.ok_or("missing key")?;
        let v = operand(2)?.ok_or("missing value")?;
        let mut state = operand(3)?;
        if state.is_some_and(|t| t.shape() != state_shape) {
            return Err("expected past_state matching present_state".into());
        }
        let decay = operand(4)?;
        let beta = operand(5)?;
        let b = &self.b;
        let pack = |x: Tensor, d| b.transpose(&b.reshape(&x, [batch, seq, h, d])?, [0, 2, 1, 3]);
        let q = pack(q, dk)?;
        let k = pack(k, dk)?;
        let v = pack(v, dv)?;
        let gate = |x: Tensor| -> Result<Tensor> {
            if x.shape() != [batch, seq, h] {
                return Err("expected one scalar gate per token and head".into());
            }
            Ok(pack(x, 1)?)
        };
        let decay = decay.map(gate).transpose()?;
        let beta = beta.map(gate).transpose()?;
        let mut output = Vec::new();
        for start in (0..seq).step_by(BLOCK) {
            let rows = (seq - start).min(BLOCK);
            let part = |x: Tensor| b.slice(&x, [0, 0, start, 0], [batch, h, rows, x.shape()[3]]);
            let block = Block {
                q: part(q)?,
                k: part(k)?,
                v: part(v)?,
                decay: decay.map(part).transpose()?,
                beta: beta.map(part).transpose()?,
            };
            let (y, next) = block.run(b, state, start + rows < seq || live.contains(&present))?;
            output.push(y);
            state = next;
        }
        let y = if output.len() == 1 {
            output[0]
        } else {
            b.concat(&output.iter().collect::<Vec<_>>(), 2, false)?
        };
        let y = b.multiplication(&y, &scalar(b, scale)?)?;
        self.values.insert(
            out,
            b.reshape(&b.transpose(&y, [0, 2, 1, 3])?, [batch, seq, values])?,
        );
        if let Some(state) = state {
            self.values.insert(present, state);
        }
        Ok(())
    }
}

struct Block {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay: Option<Tensor>,
    beta: Option<Tensor>,
}

impl Block {
    fn run(
        &self,
        b: &Builder,
        past: Option<Tensor>,
        need_state: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let rows = self.q.shape()[2];
        // Single-token decode (including a one-row tail) needs no triangular
        // solve. Avoid a degenerate 1x1 score matmul on the ANE.
        if rows == 1 {
            let prior = match (past, self.decay) {
                (Some(s), Some(g)) => Some(b.multiplication(&s, &b.exponent(&g)?)?),
                _ => past,
            };
            let u = if let Some(beta) = self.beta {
                let residual = if let Some(s) = prior {
                    b.subtraction(
                        &self.v,
                        &b.matrix_multiplication(&self.k, &s, false, false)?,
                    )?
                } else {
                    self.v
                };
                b.multiplication(&beta, &residual)?
            } else {
                self.v
            };
            let mut next = b.matrix_multiplication(&self.k, &u, true, false)?;
            if let Some(s) = prior {
                next = b.addition(&next, &s)?;
            }
            return Ok((
                b.matrix_multiplication(&self.q, &next, false, false)?,
                need_state.then_some(next),
            ));
        }
        let mask = |keep: &dyn Fn(usize, usize) -> bool| {
            embed(
                b,
                &[rows, rows],
                (0..rows * rows).map(|i| if keep(i / rows, i % rows) { 1. } else { 0. }),
            )
        };
        let lower = mask(&|i, j| i >= j)?;
        let mul = |x: &Tensor, y: &Tensor| b.multiplication(x, y);
        let mm = |x: &Tensor, y: &Tensor| b.matrix_multiplication(x, y, false, false);
        let dot = |x: &Tensor, y: &Tensor| b.matrix_multiplication(x, y, false, true);
        let last = |x: &Tensor| {
            let mut size = x.shape().to_vec();
            size[2] = 1;
            b.slice(x, [0, 0, rows - 1, 0], size)
        };
        // D[i,j] is exp(sum(g[j+1..=i])). Mask before exp as well as
        // after it, so large positive anti-causal differences never overflow.
        let (weights, carry) = if let Some(g) = self.decay {
            let prefix = mm(&lower, &g)?;
            let diff = b.subtraction(&prefix, &b.transpose(&prefix, [0, 1, 3, 2])?)?;
            (
                mul(&b.exponent(&mul(&diff, &lower)?)?, &lower)?,
                Some(b.exponent(&prefix)?),
            )
        } else {
            (lower, None)
        };
        let read = |x: &Tensor, s: &Tensor| -> Result<Tensor> {
            let y = mm(x, s)?;
            Ok(if let Some(c) = carry { mul(&y, &c)? } else { y })
        };
        // Solve U = rhs + M U by merging adjacent triangular blocks.
        // For diagonal inverses A and B the new lower-left block is
        // B M21 A. Each level handles all sibling pairs in parallel.
        // Avoid powers of M: highly correlated keys give huge intermediate
        // binomial coefficients even when the final inverse is well bounded.
        let u = if let Some(beta) = self.beta {
            let residual = if let Some(s) = past {
                b.subtraction(&self.v, &read(&self.k, &s)?)?
            } else {
                self.v
            };
            let rhs = mul(&beta, &residual)?;
            let gram = dot(&mul(&self.k, &beta)?, &self.k)?;
            let m = mul(&gram, &weights)?;
            let mut inv = mask(&|i, j| i == j)?;
            let mut span = 1;
            while span < rows {
                let siblings = mask(&|i, j| i > j && (i ^ j) / span == 1)?;
                let cross = mul(&m, &siblings)?;
                inv = if span == 1 {
                    b.subtraction(&inv, &cross)?
                } else {
                    b.subtraction(&inv, &mm(&inv, &mm(&cross, &inv)?)?)?
                };
                span *= 2;
            }
            mm(&inv, &rhs)?
        } else {
            self.v
        };
        let scores = mul(&dot(&self.q, &self.k)?, &weights)?;
        let mut y = mm(&scores, &u)?;
        if let Some(s) = past {
            y = b.addition(&y, &read(&self.q, &s)?)?;
        }
        if !need_state {
            return Ok((y, None));
        }
        let k = if carry.is_some() {
            mul(&self.k, &b.transpose(&last(&weights)?, [0, 1, 3, 2])?)?
        } else {
            self.k
        };
        let mut next = b.matrix_multiplication(&k, &u, true, false)?;
        if let Some(s) = past {
            let prior = if let Some(c) = carry {
                mul(&s, &last(&c)?)?
            } else {
                s
            };
            next = b.addition(&next, &prior)?;
        }
        Ok((y, Some(next)))
    }
}
