use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use objc2::rc::Retained;
use objc2_foundation::{NSData, NSQualityOfService};

use crate::Error;
use crate::apple_neural_engine::{
    ANEClient, ANEInMemoryModel, ANEInMemoryModelDescriptor, ANEModel, ANERequest, ModelAttributes,
};
use crate::ir::{MilProgram, catch_native};

// Compare MIL and weights before the native descriptor hashes them. Keep
// only ordered digests so an idle model need not retain its source buffers.
#[derive(PartialEq, Eq)]
struct ProgramKey {
    text: [u8; 32],
    weights: Vec<[u8; 32]>,
}

fn digest(bytes: &[u8]) -> Option<[u8; 32]> {
    // CommonCrypto is part of libSystem on macOS.
    unsafe extern "C" {
        fn CC_SHA256(data: *const libc::c_void, len: u32, out: *mut u8) -> *mut u8;
    }
    let mut out = [0; 32];
    let len = u32::try_from(bytes.len()).ok()?;
    // SAFETY: bytes is readable for len bytes, out is a distinct 32-byte
    // destination and the one-shot call retains neither pointer.
    let result = unsafe { CC_SHA256(bytes.as_ptr().cast(), len, out.as_mut_ptr()) };
    (!result.is_null()).then_some(out)
}

impl ProgramKey {
    fn new(mil: &MilProgram) -> Option<Self> {
        let text = digest(mil.text.as_bytes())?;
        let bytes = &mil.weights;
        // Bound worker count independently of model size. Small models stay
        // on the calling thread. Fall back to independent loading on failure.
        const MIN_BYTES: usize = 8 << 20;
        let workers = (bytes.len() / MIN_BYTES).clamp(1, 8);
        let weights = if workers == 1 {
            vec![digest(bytes)?]
        } else {
            std::thread::scope(|scope| {
                let mut chunks = bytes.chunks(bytes.len().div_ceil(workers));
                let first = chunks.next()?;
                let jobs = chunks
                    .map(|chunk| {
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || digest(chunk))
                            .ok()
                    })
                    .collect::<Option<Vec<_>>>()?;
                let mut hashes = vec![digest(first)?];
                for job in jobs {
                    hashes.push(job.join().ok()??);
                }
                Some(hashes)
            })?
        };
        Some(Self { text, weights })
    }
}

// Serialize lookup and native load so simultaneous builds cannot both miss.
struct Resident {
    key: ProgramKey,
    qos: NSQualityOfService,
    program: Weak<LoadedProgram>,
}

static MODEL_LIFECYCLE: Mutex<Vec<Resident>> = Mutex::new(Vec::new());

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
    pub fn new(
        mil: MilProgram,
        descriptor: &crate::CompilationDescriptor,
        stateless: bool,
    ) -> Result<Arc<Self>, Error> {
        let key =
            if stateless && descriptor.share_loaded_program && !descriptor.require_cached_model {
                ProgramKey::new(&mil)
            } else {
                None
            };
        let mut live = MODEL_LIFECYCLE.lock().map_err(|_| Error::Synchronization)?;
        objc2::rc::autoreleasepool(|_| {
            catch_native(|| {
                let qos = descriptor.quality_of_service;
                if let Some(key) = &key {
                    // Only upgrade matching entries. Dropping the last strong
                    // reference inside this lock would re-enter Drop.
                    if let Some(hit) = live
                        .iter()
                        .filter(|e| e.qos == qos && &e.key == key)
                        .find_map(|e| e.program.upgrade())
                    {
                        return Ok(hit);
                    }
                }
                let text = NSData::from_vec(mil.text.into_bytes());
                let weights = NSData::from_vec(mil.weights);
                let program =
                    ANEInMemoryModel::new(&*ANEInMemoryModelDescriptor::new(&text, &weights)?)?;
                let client = ANEClient::shared()?;
                let model = Self::load(&program, &text, &weights, descriptor)?;
                let loaded = Arc::new(Self {
                    program,
                    model,
                    client,
                    qos,
                    dispatch: Mutex::new(()),
                });
                if let Some(key) = key {
                    live.push(Resident {
                        key,
                        qos,
                        program: Arc::downgrade(&loaded),
                    });
                }
                Ok(loaded)
            })
        })?
    }

    fn load(
        program: &ANEInMemoryModel,
        text: &NSData,
        weights: &NSData,
        descriptor: &crate::CompilationDescriptor,
    ) -> Result<Retained<ANEModel>, Error> {
        let qos = descriptor.quality_of_service;
        if program.is_compiled() {
            match program.load(qos) {
                Ok(()) => {
                    let model = program.model()?;
                    return Ok(model);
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
                &[("model.mil", text), ("weights/weight.bin", weights)],
            )?;
            program.compile(qos)?;
            Ok(program.load(qos)?)
        })();
        let _ = std::fs::remove_dir_all(&directory);
        loaded?;
        let model = program.model()?;
        Ok(model)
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
        let mut live = MODEL_LIFECYCLE
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        live.retain(|entry| entry.program.strong_count() != 0);
        let _ = self.program.unload(self.qos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_key_covers_mil_and_the_last_partial_weight_chunk() {
        let mut mil = MilProgram {
            text: "first".into(),
            weights: vec![0; (16 << 20) + 1],
            outputs: Vec::new(),
        };
        let key = ProgramKey::new(&mil).unwrap();
        assert_eq!(key.weights.len(), 2);
        assert!(key == ProgramKey::new(&mil).unwrap());
        *mil.weights.last_mut().unwrap() = 1;
        assert!(key != ProgramKey::new(&mil).unwrap());
        *mil.weights.last_mut().unwrap() = 0;
        mil.text.push('2');
        assert!(key != ProgramKey::new(&mil).unwrap());
    }
}
