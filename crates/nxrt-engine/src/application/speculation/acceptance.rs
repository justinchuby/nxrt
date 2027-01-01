//! Consume the graph's accepted IDs once. No proposal or verifier is
//! accessible through this driver.
use crate::application::{TensorExecutor, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::program::GraphAcceptance;
use nxrt_session::Tensor;

pub struct AcceptedTokens {
    model: TensorModel,
    binding: GraphAcceptance,
}
impl AcceptedTokens {
    pub(in crate::application) fn new(
        mut model: TensorModel,
        binding: GraphAcceptance,
        key: &str,
    ) -> Result<Self> {
        let crate::application::Backend::Program(owner) = &mut model.0.backend else {
            anyhow::bail!("graph acceptance requires a program")
        };
        owner.runtime.bind_interface(key)?;
        Ok(Self { model, binding })
    }
    /// Return the committed int64 token matrix exactly as emitted.
    pub fn run(&mut self, prompt: &Tensor) -> Result<Tensor> {
        let mut outputs = self
            .model
            .run(&[(&self.binding.prompt, prompt)], &["tokens"])?;
        outputs.pop().context("graph did not emit tokens")
    }
}
impl TensorExecutor for AcceptedTokens {
    fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        ensure!(
            outputs == ["tokens"] && inputs.len() == 1 && inputs[0].0 == self.binding.prompt,
            "supply {} and select tokens",
            self.binding.prompt
        );
        Ok(vec![self.run(inputs[0].1)?])
    }
}
