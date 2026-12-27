use std::path::Path;
use std::sync::{Mutex, PoisonError};

use objc2::rc::Retained;
use objc2_foundation::{NSData, NSQualityOfService};

use crate::Error;
use crate::apple_neural_engine::{
    ANEClient, ANEInMemoryModel, ANEInMemoryModelDescriptor, ANEModel, ANERequest, ModelAttributes,
};
use crate::ir::{MilProgram, catch_native};

static MODEL_LIFECYCLE: Mutex<()> = Mutex::new(());

pub struct LoadedProgram {
    program: Retained<ANEInMemoryModel>,
    model: Retained<ANEModel>,
    client: Retained<ANEClient>,
    qos: NSQualityOfService,
    dispatch: Mutex<()>,
}
// SAFETY: lifecycle and dispatch locks serialize native model calls.
unsafe impl Send for LoadedProgram {}
unsafe impl Sync for LoadedProgram {}

impl LoadedProgram {
    pub fn new(mil: MilProgram, descriptor: &crate::CompilationDescriptor) -> Result<Self, Error> {
        let _lifecycle = MODEL_LIFECYCLE.lock().map_err(|_| Error::Synchronization)?;
        let (program, model) =
            objc2::rc::autoreleasepool(|_| catch_native(|| Self::load(mil, descriptor)))??;
        Ok(Self {
            program,
            model,
            client: ANEClient::shared()?,
            qos: descriptor.quality_of_service,
            dispatch: Mutex::new(()),
        })
    }
    fn load(
        mil: MilProgram,
        descriptor: &crate::CompilationDescriptor,
    ) -> Result<(Retained<ANEInMemoryModel>, Retained<ANEModel>), Error> {
        let qos = descriptor.quality_of_service;
        let text = NSData::from_vec(mil.text.into_bytes());
        let weights = NSData::from_vec(mil.weights);
        let program = ANEInMemoryModel::new(&*ANEInMemoryModelDescriptor::new(&text, &weights)?)?;
        if program.is_compiled() {
            match program.load(qos) {
                Ok(()) => {
                    let model = program.model()?;
                    return Ok((program, model));
                }
                Err(e) if descriptor.require_cached_model => return Err(Error::CacheLoad(e)),
                Err(_) => program.purge_compiled_model(),
            }
        } else if descriptor.require_cached_model {
            return Err(Error::CacheMiss);
        }
        let directory = std::env::temp_dir().join(program.identifier()?);
        let loaded: Result<(), Error> = (|| {
            stage(
                &directory,
                &[("model.mil", &text), ("weights/weight.bin", &weights)],
            )?;
            program.compile(qos)?;
            Ok(program.load(qos)?)
        })();
        let _ = std::fs::remove_dir_all(&directory);
        loaded?;
        let model = program.model()?;
        Ok((program, model))
    }
    pub fn purge(&self) -> Result<(), Error> {
        let _lifecycle = MODEL_LIFECYCLE.lock().map_err(|_| Error::Synchronization)?;
        self.program.purge_compiled_model();
        Ok(())
    }
    pub fn model_attributes(&self) -> Result<ModelAttributes, Error> {
        Ok(self.model.model_attributes()?)
    }
    pub fn evaluate(&self, request: &ANERequest) -> Result<(), Error> {
        let _dispatch = self.dispatch.lock().map_err(|_| Error::Synchronization)?;
        Ok(self.client.evaluate(&self.model, self.qos, request)?)
    }
    pub fn map(&self, request: &ANERequest) -> Result<(), Error> {
        let _dispatch = self.dispatch.lock().map_err(|_| Error::Synchronization)?;
        Ok(self.client.map(&self.model, request)?)
    }
    pub fn unmap(&self, request: &ANERequest) {
        let _dispatch = self.dispatch.lock().unwrap_or_else(PoisonError::into_inner);
        self.client.unmap(&self.model, request);
    }
}

fn stage(directory: &Path, files: &[(&str, &NSData)]) -> Result<(), Error> {
    std::fs::create_dir_all(directory.join("weights"))?;
    for (name, data) in files.iter().filter(|(_, data)| !data.is_empty()) {
        std::fs::write(directory.join(name), unsafe { data.as_bytes_unchecked() })?;
    }
    Ok(())
}

impl Drop for LoadedProgram {
    fn drop(&mut self) {
        let _lifecycle = MODEL_LIFECYCLE
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _ = self.program.unload(self.qos);
    }
}
