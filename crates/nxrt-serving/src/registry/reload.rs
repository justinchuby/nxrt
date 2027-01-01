use super::*;

impl ModelRegistry {
    /// Re-read the configured `--models-config` or `--models-dir` source and
    /// reconcile the registry live: unchanged models stay hot and serving,
    /// removed/updated models drain gracefully, and newly added/updated eager
    /// models are loaded.
    pub async fn reload_from_source(&self) -> anyhow::Result<ReloadReport> {
        let Some(source) = self.config.reload_source.clone() else {
            anyhow::bail!(
                "live reload is unavailable because the server was not started with \
                 --models-config or --models-dir"
            );
        };
        let specs = tokio::task::spawn_blocking(move || source.load_specs())
            .await
            .context("reload config reader task panicked")??;
        self.reload_specs(specs).await
    }

    /// Diff `new_specs` against currently registered configured models, keeping
    /// unchanged loaded handles hot, draining removed/updated handles off-executor,
    /// and loading added/updated eager specs.
    pub async fn reload_specs(&self, new_specs: Vec<ModelSpec>) -> anyhow::Result<ReloadReport> {
        self.ensure_running()?;
        let _reload_guard = self.reload_lock.lock().await;
        let _policy = self.policy_lock.write().await;

        let mut report = ReloadReport::default();
        let mut to_drain: Vec<LoadedModel> = Vec::new();
        let mut to_eager_load: Vec<String> = Vec::new();

        {
            let mut inner = self.write()?;
            self.ensure_running()?;

            let mut incoming: HashMap<String, ModelSpec> = HashMap::with_capacity(new_specs.len());
            let mut incoming_order: Vec<String> = Vec::with_capacity(new_specs.len());
            for spec in new_specs {
                if incoming.contains_key(&spec.id) {
                    return Err(ReloadConflictError {
                        message: format!("duplicate model id '{}' in reload specs", spec.id),
                    }
                    .into());
                }
                if let Some(existing) = inner.available.get(&spec.id)
                    && !matches!(existing, Registration::Configured(_))
                {
                    return Err(ReloadConflictError {
                        message: format!(
                            "reload model id '{}' conflicts with a managed cache or preset \
                             registration; remove the conflicting registration or choose a \
                             distinct id",
                            spec.id
                        ),
                    }
                    .into());
                }
                incoming_order.push(spec.id.clone());
                incoming.insert(spec.id.clone(), spec);
            }

            let existing_configured: Vec<(String, ModelSpec)> = inner
                .available
                .iter()
                .filter_map(|(id, reg)| match reg {
                    Registration::Configured(spec) => Some((id.clone(), spec.clone())),
                    _ => None,
                })
                .collect();

            // 1. Remove configured entries no longer present in `incoming`.
            for (id, _) in &existing_configured {
                if !incoming.contains_key(id) {
                    inner.available.remove(id);
                    inner.pinned_overrides.remove(id);
                    if let Some(handle) = inner.remove_loaded(id) {
                        to_drain.push(handle);
                    }
                    report.removed.push(id.clone());
                }
            }

            // 2. Apply additions, updates, and in-place metadata updates.
            for id in &incoming_order {
                let new_spec = incoming.remove(id).expect("incoming key exists");
                match inner.available.get(id).cloned() {
                    Some(Registration::Configured(old_spec)) => {
                        if old_spec.path == new_spec.path
                            && old_spec.package_variant == new_spec.package_variant
                        {
                            // Unchanged weights: keep loaded handle HOT!
                            let pin_changed = old_spec.pinned != new_spec.pinned;
                            if pin_changed {
                                inner.pinned_overrides.remove(id);
                            }
                            let effective_pin = inner
                                .pinned_overrides
                                .get(id)
                                .copied()
                                .unwrap_or(new_spec.pinned);
                            if let Some(handle) = inner.models.get(id) {
                                handle.set_pinned(effective_pin);
                            } else if !old_spec.eager && new_spec.eager {
                                // Only trigger eager load on an explicit lazy -> eager
                                // transition; do not re-load an unchanged eager model
                                // that was previously evicted by a cap/budget.
                                to_eager_load.push(id.clone());
                            }
                            inner
                                .available
                                .entries
                                .insert(id.clone(), Registration::Configured(new_spec));
                            report.unchanged.push(id.clone());
                        } else {
                            // Path or variant changed: gracefully drain old handle and re-register.
                            inner
                                .available
                                .insert(id.clone(), Registration::Configured(new_spec.clone()));
                            if old_spec.pinned != new_spec.pinned {
                                inner.pinned_overrides.remove(id);
                            }
                            if let Some(handle) = inner.remove_loaded(id) {
                                to_drain.push(handle);
                            }
                            if new_spec.eager {
                                to_eager_load.push(id.clone());
                            }
                            report.updated.push(id.clone());
                        }
                    }
                    None => {
                        let eager = new_spec.eager;
                        inner
                            .available
                            .insert(id.clone(), Registration::Configured(new_spec));
                        if eager {
                            to_eager_load.push(id.clone());
                        }
                        report.added.push(id.clone());
                    }
                    Some(_) => unreachable!("validated non-Configured conflicts before mutating"),
                }
            }

            // Reconcile default_id if the previous default was removed.
            if inner
                .default_id
                .as_deref()
                .is_none_or(|default| !inner.available.contains_key(default))
            {
                inner.default_id = incoming_order
                    .first()
                    .cloned()
                    .or_else(|| inner.available.keys().min().cloned());
            }
        }

        // Gracefully drain removed/updated handles off the async executor while
        // still holding `_policy` write lock so no concurrent request-driven load
        // can race ahead of teardown and exceed `--max-loaded-memory`.
        if !to_drain.is_empty() {
            tokio::task::spawn_blocking(move || release_handles(to_drain))
                .await
                .context("reload graceful-drain task panicked")?;
        }

        // Release the policy write lock before calling `self.load()` (which takes
        // `policy_lock.read()`). Any still-in-flight retired workers remain charged
        // via `retired_bytes` until their exit witnesses complete.
        drop(_policy);

        for id in to_eager_load {
            match self.load_resident(&id).await {
                Ok(_) => report.loaded.push(id),
                Err(err) => report.failed.push(ReloadFailure {
                    id,
                    error: format!("{err:#}"),
                }),
            }
        }

        report.added.sort();
        report.updated.sort();
        report.removed.sort();
        report.unchanged.sort();
        report.loaded.sort();
        tracing::info!(
            added = report.added.len(),
            updated = report.updated.len(),
            removed = report.removed.len(),
            unchanged = report.unchanged.len(),
            loaded = report.loaded.len(),
            failed = report.failed.len(),
            "completed live model registry reload"
        );
        Ok(report)
    }

    pub fn unload(&self, id: &str) -> anyhow::Result<UnloadOutcome> {
        // The write lock is released before the join: waiting for a generation
        // to finish while holding it would stall every other model's requests.
        let (unloaded, cancelled) = {
            let mut inner = self.write()?;
            let cancelled = inner.available.cancel_load(id);
            (inner.remove_loaded(id), cancelled)
        };
        match unloaded {
            Some(handle) => {
                release_handle(handle);
                tracing::info!(id = %id, "unloaded model");
                Ok(UnloadOutcome::RemovedReady)
            }
            None if cancelled => Ok(UnloadOutcome::CancelledPreparing),
            None => anyhow::bail!(
                "model '{id}' is not loaded and has no preparing ticket to cancel; load a registered model before unloading"
            ),
        }
    }

    pub(super) fn get_loaded(&self, id: &str) -> Result<Option<LoadedModel>, RegistryError> {
        Ok(self.read()?.models.get(id).cloned())
    }

    pub(super) fn registration_for(&self, id: &str) -> Result<Option<Registration>, RegistryError> {
        Ok(self.read()?.available.get(id).cloned())
    }

    pub fn register_transfer(
        &self,
        job: Arc<crate::model_management::TransferJob>,
        reservation: Option<&Arc<RemotePresetSource>>,
    ) -> anyhow::Result<()> {
        let mut inner = self.write()?;
        self.ensure_running()?;
        anyhow::ensure!(
            match inner.available.get(job.id()) {
                None => true,
                Some(Registration::Cached(package)) =>
                    package.artifacts().is_some() && Arc::strong_count(package) == 1,
                Some(Registration::RemotePreset {
                    publication: RemotePublication::Pending,
                    cached_source,
                    ..
                }) =>
                    remote_download_authorized(&inner, job.request(), reservation)
                        && cached_source
                            .as_ref()
                            .is_none_or(|package| Arc::strong_count(package) == 1),
                _ => false,
            },
            "model '{}' is already registered or retains active cache owners; release active owners and refresh /models before starting another source",
            job.id()
        );
        if let Some(Registration::RemotePreset { publication, .. }) =
            inner.available.get_mut(job.id())
        {
            *publication = RemotePublication::Transfer(job);
        } else {
            inner
                .available
                .insert(job.id().into(), Registration::Transfer(job));
        }
        Ok(())
    }

    pub fn transfer(
        &self,
        id: &str,
    ) -> Result<Option<Arc<crate::model_management::TransferJob>>, RegistryError> {
        Ok(match self.read()?.available.get(id) {
            Some(Registration::Transfer(job))
            | Some(Registration::RemotePreset {
                publication: RemotePublication::Transfer(job),
                ..
            }) => Some(Arc::clone(job)),
            _ => None,
        })
    }

    pub fn transfers(
        &self,
    ) -> Result<Vec<Arc<crate::model_management::TransferJob>>, RegistryError> {
        Ok(self
            .read()?
            .available
            .values()
            .filter_map(|source| match source {
                Registration::Transfer(job)
                | Registration::RemotePreset {
                    publication: RemotePublication::Transfer(job),
                    ..
                } => Some(Arc::clone(job)),
                _ => None,
            })
            .collect())
    }

    pub fn unregister_transfer(
        &self,
        job: &Arc<crate::model_management::TransferJob>,
    ) -> anyhow::Result<()> {
        let mut inner = self.write()?;
        anyhow::ensure!(
            matches!(inner.available.get(job.id()),Some(Registration::Transfer(current) | Registration::RemotePreset { publication: RemotePublication::Transfer(current), .. }) if Arc::ptr_eq(current,job)),
            "model '{}' changed registration during transfer removal; refresh /models and retry",
            job.id()
        );
        if let Some(Registration::RemotePreset { publication, .. }) =
            inner.available.get_mut(job.id())
        {
            *publication = RemotePublication::Pending;
        } else {
            inner.available.remove(job.id());
        }
        Ok(())
    }

    pub async fn register_cached(
        &self,
        package: Arc<crate::model_cache::PublishedPackage>,
        transfer: Option<Arc<crate::model_management::TransferJob>>,
    ) -> Result<(), crate::model_cache::CacheOperationError> {
        let id = package.id().to_owned();
        let guard = self.load_guard(&id).await;
        let _held = guard.lock().await;
        let result = (|| -> anyhow::Result<()> {
            let mut inner = self.write()?;
            self.ensure_running()?;
            anyhow::ensure!(
                match (inner.available.get(&id), transfer.as_ref()) {
                    (None, None) => true,
                    (
                        Some(Registration::RemotePreset {
                            publication: RemotePublication::Pending,
                            ..
                        }),
                        None,
                    ) => true,
                    (
                        Some(
                            Registration::Transfer(current)
                            | Registration::RemotePreset {
                                publication: RemotePublication::Transfer(current),
                                ..
                            },
                        ),
                        Some(expected),
                    ) => Arc::ptr_eq(current, expected),
                    _ => false,
                },
                "model '{id}' is already registered; delete its managed cache entry or choose a different model identifier"
            );
            if inner.default_id.is_none() && package.is_executable() {
                inner.default_id = Some(id.clone());
            }
            if let Some(Registration::RemotePreset {
                source,
                publication,
                cached_source,
            }) = inner.available.get_mut(&id)
            {
                *publication = if package_satisfies_remote(&package, &source.request) {
                    RemotePublication::Published(Arc::clone(&package))
                } else {
                    RemotePublication::Pending
                };
                *cached_source = Some(Arc::clone(&package));
            } else {
                inner
                    .available
                    .insert(id, Registration::Cached(Arc::clone(&package)));
            }
            Ok(())
        })();
        result.map_err(|cause| crate::model_cache::CacheOperationError { package, cause })
    }

    pub async fn remove_sidecar(
        &self,
        cache: crate::model_cache::ModelCache,
        id: String,
        kind: crate::model_hub::SidecarKind,
    ) -> anyhow::Result<()> {
        let registry = self.clone();
        tokio::task::spawn_blocking(move || {
            let mut inner=registry.write()?;
            let Some(Registration::Cached(target))=inner.available.get(&id) else {anyhow::bail!("model '{id}' is not a managed cached artifact set; download its GGUF artifacts before deleting a sidecar")};
            let Some(artifacts)=target.artifacts() else {anyhow::bail!("model '{id}' has no independently removable artifact sidecar roles; preserve authored executable assets, or delete an unused cached preset as a whole")};
            let Some(sidecar)=artifacts.sidecars.iter().find(|s|s.kind==kind) else {return Ok(())};
            let removed=sidecar.files.iter().cloned().collect::<std::collections::BTreeSet<_>>();
            for source in inner.available.values() {
                if let Registration::Transfer(job) | Registration::RemotePreset { publication: RemotePublication::Transfer(job), .. }=source && job.conflicts_with_files(target.plan(),&removed) {
                    anyhow::bail!("sidecar deletion for '{id}' conflicts with incomplete transfer '{}' sharing the same repository/commit/file; finish or cancel that transfer and retry",job.id());
                }
            }
            anyhow::ensure!(!inner.available.values().any(|source| source.pins_managed_files(target.plan(), &removed)), "shared sidecar deletion for '{id}' conflicts with a configured preset retaining these repository/commit/file assets; remove that preset and release its owners before deleting the sidecar");
            let mut affected=Vec::new();
            for source in inner.available.values() {
                if let Registration::Cached(package)=source && package.artifacts().is_some() && package.plan().same_source(target.plan()) && package.plan().files().any(|(name,_)|removed.contains(name)) {
                    anyhow::ensure!(Arc::strong_count(package)==1,"model '{}' still has active cache owners; finish active requests before deleting its shared sidecar",package.id());
                    affected.push(Arc::clone(package));
                }
            }
            let replacements=cache.shrink_artifacts(&affected,&removed)?;
            for package in replacements.published {inner.available.insert(package.id().into(),Registration::Cached(package));}
            for id in replacements.removed {inner.available.remove(&id);}
            Ok(())
        }).await.context("shared sidecar deletion task stopped; restart to recover any durable transaction")?
    }

    pub async fn remove_cached(
        &self,
        cache: crate::model_cache::ModelCache,
        id: String,
    ) -> anyhow::Result<()> {
        if !self.contains_available(&id)? {
            return Ok(());
        }
        let held = self.load_guard(&id).await.lock_owned().await;
        let registry = self.clone();
        // Once admitted, mutation and cleanup finish even if the HTTP waiter
        // disconnects. The blocking task owns the per-model guard throughout.
        tokio::task::spawn_blocking(move || {
            let _held = held;
            registry.remove_cached_owned(&cache, &id)
        })
        .await
        .context("cached model removal task panicked")?
    }

    pub(super) fn remove_cached_owned(
        &self,
        cache: &crate::model_cache::ModelCache,
        id: &str,
    ) -> anyhow::Result<()> {
        let (package, handle) = {
            let mut inner = self.write()?;
            match inner.available.get(id) {
                None => return Ok(()),
                Some(
                    Registration::Configured(_)
                    | Registration::Preset { .. }
                    | Registration::RemotePreset { .. },
                ) => anyhow::bail!(
                    "model '{id}' is operator-configured and is not owned by the model cache; use /models/unload to release it, and edit the model configuration to remove it"
                ),
                Some(Registration::Cached(_)) => {}
                Some(Registration::Transfer(_)) => anyhow::bail!(
                    "model '{id}' still has an incomplete transfer; pause and cancel it through /models before removing the cached source"
                ),
            }
            let Some(Registration::Cached(package)) = inner.available.remove(id) else {
                unreachable!("checked cached registration under exclusive lock")
            };
            (package, inner.remove_loaded(id))
        };
        if let Some(handle) = handle {
            // Deletion explicitly stops the instance, unlike an ordinary
            // unload that may let retained request handles finish later.
            handle.shutdown();
        }
        if let Err(failure) = cache.remove(package) {
            self.write()?
                .available
                .insert(id.into(), Registration::Cached(failure.package));
            return Err(failure.cause.context(format!(
                "remove cached model '{id}'; its registration was restored"
            )));
        }
        let mut inner = self.write()?;
        if inner.default_id.as_deref() == Some(id) {
            inner.default_id = inner
                .available
                .iter()
                .filter(|(_, source)| match source {
                    Registration::Configured(_)
                    | Registration::Preset { .. }
                    | Registration::RemotePreset { .. } => true,
                    Registration::Cached(package) => package.is_executable(),
                    Registration::Transfer(_) => false,
                })
                .map(|(id, _)| id)
                .min()
                .cloned();
        }
        Ok(())
    }
}
