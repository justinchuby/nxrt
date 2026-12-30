//! Reserve destinations before submission and expose only fenced outputs.
use super::*;

pub(super) trait ReplayTarget: Copy {
    type Storage: AsMut<[HostOrtValue]>;
    type Outputs;
    fn reserve(
        self,
        slots: &[usize],
        partition: &Partition,
        host: &HostProvider,
    ) -> Result<Self::Storage>;
    fn collect_outputs(
        self,
        slots: &[usize],
        count: usize,
        storage: Self::Storage,
    ) -> Self::Outputs;
}

impl<T: ReadbackTarget> ReplayTarget for T {
    type Storage = Vec<HostOrtValue>;
    type Outputs = Vec<Option<T::Output>>;

    fn reserve(
        self,
        slots: &[usize],
        partition: &Partition,
        host: &HostProvider,
    ) -> Result<Self::Storage> {
        ReadbackPlan::Prepared(slots).prepare(partition, host, self)
    }

    fn collect_outputs(
        self,
        slots: &[usize],
        count: usize,
        storage: Self::Storage,
    ) -> Self::Outputs {
        let mut result: Vec<_> = std::iter::repeat_with(|| None).take(count).collect();
        for (&index, host) in slots.iter().zip(storage) {
            result[index] = Some(self.finish(host));
        }
        result
    }
}

// Fixed append writers return one public result. Keep both the transfer
// destination and the completed result inline, even with private KV outputs.
#[derive(Clone, Copy)]
pub(super) struct SingleOutput<'a>(pub(super) &'a Arc<dyn crate::ExecutionProvider>);

impl ReplayTarget for SingleOutput<'_> {
    type Storage = [HostOrtValue; 1];
    type Outputs = (usize, PluginHostReadback);

    fn reserve(
        self,
        slots: &[usize],
        partition: &Partition,
        host: &HostProvider,
    ) -> Result<Self::Storage> {
        let &[slot] = slots else {
            return Err(kernel_error(format!(
                "single-output replay has {} Host outputs. Prepare exactly one Host slot or use run_in",
                slots.len()
            )));
        };
        Ok([self.0.prepare_readback(&partition.outputs[slot], host)?])
    }

    fn collect_outputs(self, slots: &[usize], _: usize, [host]: Self::Storage) -> Self::Outputs {
        (slots[0], self.0.finish(host))
    }
}
