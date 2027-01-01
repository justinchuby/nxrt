//! A structural fast path for one to three bound calls followed by one event.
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

pub(super) struct EventLoop<'a> {
    first: Call<'a>,
    second: Option<Call<'a>>,
    third: Option<Call<'a>>,
    output: usize,
    value: Register,
}
impl<'a> EventLoop<'a> {
    pub(super) fn select(body: &'a Block, policy: Strategy) -> Option<Self> {
        if policy != Strategy::Specialize {
            return None;
        }
        let [
            calls @ ..,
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
        let (first, second, third) = match calls {
            [a] => (Self::call(a)?, None, None),
            [a, b] => (Self::call(a)?, Some(Self::call(b)?), None),
            [a, b, c] => (Self::call(a)?, Some(Self::call(b)?), Some(Self::call(c)?)),
            _ => return None,
        };
        Some(Self {
            first,
            second,
            third,
            output: *output,
            value: *value,
        })
    }
    fn call(op: &'a Instruction) -> Option<Call<'a>> {
        match op {
            Instruction::Invoke {
                component,
                inputs,
                outputs,
            } => Some((*component, inputs, outputs)),
            _ => None,
        }
    }
    pub(super) fn run(&self, frame: &mut execute::Frame<'_>) -> Result<()> {
        for (id, inputs, outputs) in std::iter::once(self.first)
            .chain(self.second)
            .chain(self.third)
        {
            frame.tick()?;
            frame.invoke(id, inputs, outputs)?;
        }
        frame.tick()?;
        frame.event(self.output, frame.get(self.value)?.clone())
    }
}
