//! A structural fast path for two bound calls followed by one event.
//! Inline dispatch only. Each call keeps the original session, inputs,
//! slot updates, cancellation polls, budget charges and numerical behavior.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Strategy {
    /// Execute every primitive through the reference interpreter.
    Reference,
    /// Reuse carry storage, keeping interpreter dispatch.
    Reuse,
    /// Also specialize matching loop bodies after expansion.
    #[default]
    Specialize,
}

type Call<'a> = (ComponentIndex, &'a [Option<Register>], &'a [Register]);

pub(super) struct Pair<'a> {
    calls: [Call<'a>; 2],
    output: usize,
    value: Register,
}
impl<'a> Pair<'a> {
    pub(super) fn select(body: &'a Block, policy: Strategy) -> Option<Self> {
        if policy != Strategy::Specialize {
            return None;
        }
        let [
            Instruction::Invoke {
                component: a,
                inputs: x,
                outputs: y,
            },
            Instruction::Invoke {
                component: b,
                inputs: z,
                outputs: w,
            },
            Instruction::Emit {
                output,
                mode: Mode::Event,
                value: Some(value),
                axis: None,
                parameters: None,
            },
        ] = body.as_slice()
        else {
            return None;
        };
        Some(Self {
            calls: [(*a, x, y), (*b, z, w)],
            output: *output,
            value: *value,
        })
    }
    pub(super) fn run(&self, frame: &mut execute::Frame<'_>) -> Result<()> {
        for &(id, inputs, outputs) in &self.calls {
            frame.tick()?;
            frame.invoke(id, inputs, outputs)?;
        }
        frame.tick()?;
        frame.event(self.output, frame.get(self.value)?.clone())
    }
}
