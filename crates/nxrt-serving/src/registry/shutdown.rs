use super::*;

impl ModelRegistry {
    pub fn begin_shutdown(&self) -> anyhow::Result<Vec<LoadedModel>> {
        let inner = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        self.stopping.send_replace(true);
        self.residents.stop();
        for operation in self
            .load_operations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            operation.control.cancel();
        }
        for control in inner.available.loading.values() {
            control.cancel();
        }
        let drivers = inner.models.values().cloned().collect::<Vec<_>>();
        let retired = inner.retired.clone();
        drop(inner);
        for driver in &drivers {
            driver.request_shutdown();
        }
        for owner in retired {
            owner.request_shutdown();
        }
        Ok(drivers)
    }

    pub async fn finish_shutdown_retired(&self) -> anyhow::Result<()> {
        let owners = self
            .inner
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .retired
            .clone();
        for owner in owners {
            owner.wait().await?;
        }
        self.inner
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .retired
            .retain(|owner| !owner.is_complete());
        Ok(())
    }
}
