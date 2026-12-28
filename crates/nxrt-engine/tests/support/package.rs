//! A private package directory owned for the lifetime of a workflow test.
use std::path::Path;

pub struct TestPackage(tempfile::TempDir);

impl TestPackage {
    pub fn new(label: &str) -> std::io::Result<Self> {
        tempfile::Builder::new().prefix(label).tempdir().map(Self)
    }
}

impl std::ops::Deref for TestPackage {
    type Target = Path;

    fn deref(&self) -> &Path {
        self.0.path()
    }
}
