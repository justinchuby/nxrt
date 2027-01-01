use super::*;

impl ModelRegistry {
    /// Load (or return the already-loaded) model for `id`.
    ///
    /// Model preparation and the blocking wait for the owner's ready handshake
    /// run on a blocking thread pool; engine construction runs on the owner
    /// worker itself. The registry lock is only taken for the brief insert +
    /// eviction critical section afterwards. A per-id async guard serialises
    /// concurrent loads of the same id so the model is built only once.
    pub async fn load(&self, id: &str) -> anyhow::Result<Arc<ModelHandle>> {
        Ok(self.load_resident(id).await?.into_engine()?)
    }

    pub async fn load_resident(&self, id: &str) -> anyhow::Result<LoadedModel> {
        self.ensure_running()?;
        if let Some(model) = self.get_loaded(id)? {
            return Ok(model);
        }
        let control = nxrt_engine::ModelLoadControl::uncancelled();
        let (completion, done) = tokio::sync::watch::channel(false);
        {
            // Enrollment and the stop barrier use the same registry lock.
            let _registry = self.read()?;
            self.ensure_running()?;
            let mut operations = self
                .load_operations
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            operations.retain(|operation| !*operation.done.borrow());
            operations.push(LoadOperation {
                control: control.clone(),
                done,
            });
        }
        let registry = self.clone();
        let name = id.to_owned();
        let actual_control = control.clone();
        let supervisor = tokio::spawn(async move {
            let result = registry.load_owned(&name, actual_control).await;
            completion.send_replace(true);
            result
        });
        let mut waiter = LoadWaiter {
            control,
            published: false,
        };
        let result = supervisor
            .await
            .context("model constructor supervisor panicked")?;
        waiter.published = true;
        result
    }

    pub async fn finish_shutdown_loads(&self) -> anyhow::Result<()> {
        let completions = {
            let operations = self
                .load_operations
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            operations
                .iter()
                .map(|operation| operation.done.clone())
                .collect::<Vec<_>>()
        };
        for mut completion in completions {
            completion
                .wait_for(|done| *done)
                .await
                .context("model constructor supervisor ended without its owner teardown witness")?;
        }
        self.load_operations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        Ok(())
    }

    pub(super) async fn load_owned(
        &self,
        id: &str,
        supplied_control: nxrt_engine::ModelLoadControl,
    ) -> anyhow::Result<LoadedModel> {
        self.ensure_running()?;
        supplied_control.check(nxrt_engine::ModelLoadPhase::OpenSource)?;
        self.materialize_cached_source_policy(id)?;
        // Fast path: already loaded.
        if let Some(handle) = self.get_loaded(id)? {
            return Ok(handle);
        }
        // Reject unknown ids before allocating a per-id guard. Resolve the spec
        // only after that guard, so a waiting load cannot resurrect a removed
        // registration or open a superseded package path.
        anyhow::ensure!(self.contains_available(id)?, "unknown model id '{id}'");

        self.resolve_remote_before_load(id).await?;

        // Serialise concurrent Engine loads only after remote publication.
        let guard = self.load_guard(id).await;
        let _held = guard.lock().await;
        supplied_control.check(nxrt_engine::ModelLoadPhase::OpenSource)
            .with_context(||format!("model '{id}' load waiter was cancelled after its per-id guard; retry with a fresh request"))?;

        // Re-check after acquiring the guard: another waiter may have loaded it.
        if let Some(handle) = self.get_loaded(id)? {
            return Ok(handle);
        }
        let _policy = self.policy_lock.read().await;
        supplied_control
            .check(nxrt_engine::ModelLoadPhase::OpenSource)
            .with_context(|| {
                format!("model '{id}' load waiter was cancelled while awaiting source policy; retry with a fresh request")
            })?;
        let (registration, mut attempt) = {
            let mut inner = self.write()?;
            let registration = inner.available.get(id).cloned().ok_or_else(|| {
                anyhow::anyhow!(
                    "model '{id}' was removed while waiting to load; register its source and retry"
                )
            })?;
            self.ensure_running()?;
            let control = inner.available.begin_load(id, supplied_control)?;
            let attempt = LoadAttemptGuard {
                inner: Arc::clone(&self.inner),
                id: id.to_owned(),
                control,
                published: false,
            };
            (registration, attempt)
        };
        let control = attempt.control.clone();
        #[cfg(any(test, feature = "test-support"))]
        let control = match &self.config.model_load_observer {
            Some(observer) => control.with_phase_observer(Arc::clone(&observer.0)),
            None => control,
        };
        attempt.control = control.clone();
        let mut spec = registration
            .spec()
            .with_context(|| format!("resolve executable source for model '{id}'"))?;
        if spec.preset.is_none() {
            let inner = self.read()?;
            spec.preset = inner
                .cached_defaults
                .get(id)
                .cloned()
                .or_else(|| inner.startup_defaults.clone());
        }

        if let Some(package) = registration.package() {
            package.apply_source_defaults(&mut spec);
        }
        // Count limits govern published models. Avoid a doomed build, but
        // keep the incumbent until successful publication when only count binds.
        if let Some(limit) = self.config.max_loaded_models {
            self.read()?.plan_eviction(Some(limit), None, 0, id)?;
        }
        // Pre-load byte-budget admission & reservation: atomically plan and
        // evict idle unpinned LRU models *before* constructing the incoming
        // model, and reserve `incoming_bytes` across construction so concurrent
        // loads of distinct IDs cannot jointly exceed `--max-loaded-memory`.
        let mut budget_reservation = if let Some(max_bytes) = self.config.max_loaded_memory_bytes {
            let incoming_bytes = spec.estimated_source_bytes();
            let pre_evicted = {
                let mut inner = self.write()?;
                let evicted =
                    inner.evict_for_incoming(None, Some(max_bytes), incoming_bytes, id)?;
                inner
                    .in_flight_load_bytes
                    .insert(id.to_owned(), incoming_bytes);
                evicted
            };
            let guard = LoadBudgetReservation {
                inner: Arc::clone(&self.inner),
                id: id.to_owned(),
                active: true,
            };
            if !pre_evicted.is_empty() {
                tokio::task::spawn_blocking(move || release_handles(pre_evicted))
                    .await
                    .context("pre-load model eviction task panicked")?;
            }
            Some(guard)
        } else {
            None
        };
        let config = self.config_for_load()?;
        let authority_provider = Arc::clone(&self.authority_provider);
        let spec_for_build = spec.clone();
        let package = registration.package();
        tracing::info!(id = %spec.id, path = %spec.path.display(), "lazy-loading model");
        let handle = tokio::task::spawn_blocking(move || {
            // The blocking task retains its backing; the waiter's Drop cancels
            // this same ticket, so checkpoints prevent later publication.
            let handle = LoadedModel::build(&spec_for_build, &config, authority_provider, control)?;
            if let Some(package) = package
                && let Err(error) = handle.workers().bind_cached_package(&package)
            {
                // This candidate is not in the registry/retirement index yet.
                // Finish its real owner threads before the supervisor can
                // publish its constructor-completion witness.
                handle.shutdown();
                return Err(error).context("bind cached package to newly built model workers");
            }
            Ok::<_, anyhow::Error>(handle)
        })
        .await
        .context("model load task panicked")?
        .with_context(|| {
            format!(
                "failed to load model '{}' from '{}'",
                spec.id,
                spec.path.display()
            )
        })?;
        // Insert + evict under the write lock (no await held).
        let publication = (|| -> anyhow::Result<_> {
            let mut inner = self.write()?;
            self.ensure_running()?;
            if let Some(prepared) = handle.engine().and_then(|h| h.prepared_model.as_ref()) {
                prepared.checkpoint(nxrt_engine::ModelLoadPhase::RegistryPublication)?;
            }
            inner.in_flight_load_bytes.remove(id);
            if let Some(guard) = &mut budget_reservation {
                guard.disarm();
            }
            inner.available.finish_load(id, &attempt.control)?;
            let evicted = inner.evict_for_incoming(
                self.config.max_loaded_models,
                self.config.max_loaded_memory_bytes,
                handle.resident_bytes(),
                id,
            )?;
            let effective_pinned = inner.effective_pinned(id);
            handle.set_pinned(effective_pinned);
            inner.insert_loaded(handle.clone());
            attempt.published = true;
            Ok(evicted)
        })();
        let evicted = match publication {
            Ok(evicted) => evicted,
            Err(error) => {
                // A fully built candidate still owns real worker threads even
                // when its final publication ticket was cancelled.
                tokio::task::spawn_blocking(move || handle.shutdown())
                    .await
                    .context("join rejected model candidate workers")?;
                return Err(error);
            }
        };
        // Stopping an evicted engine waits for its worker, so it happens off the
        // async executor and outside the registry lock.
        if !evicted.is_empty() {
            tokio::task::spawn_blocking(move || release_handles(evicted))
                .await
                .context("model eviction task panicked")?;
        }
        if spec.warmup {
            let registry = self.clone();
            let warmup_id = id.to_owned();
            tokio::task::spawn_blocking(move || registry.warmup(&warmup_id))
                .await
                .context("model warmup task panicked")?
                .map_err(anyhow::Error::new)
                .with_context(|| format!("failed to warm model '{id}'"))?;
        }
        Ok(handle)
    }

    /// Warm a currently loaded model. Unknown and unloaded models return an
    /// error; a successfully warmed model returns a zero duration on repeats.
    pub fn warmup(&self, id: &str) -> Result<Duration, WarmupError> {
        self.get_loaded(id)
            .map_err(WarmupError::Registry)?
            .ok_or(WarmupError::NotLoaded)?
            .warmup()
            .map_err(WarmupError::Failed)
    }

    /// Unload a model: drop its handle from `models`/`order` but keep the spec in
    /// `available` so it can be lazily reloaded.  In-flight requests that already
    /// hold an `Arc<ModelHandle>` keep the engine alive until they finish.
    ///
    /// When this call holds the last reference, it waits for the engine worker
    /// to stop, so the ORT sessions and device memory are gone before it
    /// returns rather than at some unobservable later moment.
    ///
    /// **Blocking**, for that reason: an async caller must go through
    /// `spawn_blocking`.
    ///
    /// Acknowledges either a removed ready model or a revoked preparing ticket.
    /// Cancellation does not claim that the constructor's backing has already exited.
    /// A genuinely idle id remains an actionable not-loaded error.
    /// Pin or unpin a registered model so LRU count and memory-budget eviction
    /// exempt it. Persists across unload/reload cycles and immediately updates
    /// any currently loaded handle.
    pub fn set_pinned(&self, id: &str, pinned: bool) -> anyhow::Result<bool> {
        let mut inner = self.write()?;
        if !inner.available.contains_key(id) && !inner.models.contains_key(id) {
            anyhow::bail!("model '{id}' not found");
        }
        inner.pinned_overrides.insert(id.to_owned(), pinned);
        if let Some(handle) = inner.models.get(id) {
            handle.set_pinned(pinned);
        }
        tracing::info!(id = %id, pinned, "updated model pin status");
        Ok(pinned)
    }
}
