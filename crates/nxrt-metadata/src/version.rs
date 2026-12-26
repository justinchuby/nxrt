//! Schema version normalization and the gate that runs before typed parsing.
//!
//! Inference metadata uses a required `v2` core revision.
//! Optional semantic modules (task profiles, tool protocols, adapter ABIs,
//! speculative proposers) carry their own independent identity and version
//! rather than bumping a linear minor number on the core document.
//!
//! Reading `schema_version` before handing bytes to `serde` ensures a document
//! from an unsupported major/minor version fails with a clear version refusal
//! instead of a misleading `unknown field` error.

use std::fmt;
use std::path::PathBuf;

/// A `<major>.<minor>` inference-metadata schema version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SchemaVersion {
    pub major: u32,
    pub minor: u32,
}

impl SchemaVersion {
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }
}

impl fmt::Display for SchemaVersion {
    /// Numeric display for diagnostics. Writers use [`crate::SCHEMA_VERSION`].
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}.{}", self.major, self.minor)
    }
}

/// Public identity of a versioned document family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaFamily {
    InferenceMetadata,
}

impl fmt::Display for SchemaFamily {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InferenceMetadata => formatter.write_str("inference-metadata"),
        }
    }
}

/// Inclusive version interval understood by this build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupportedSchemaVersions {
    pub minimum: SchemaVersion,
    pub maximum: SchemaVersion,
}

/// Payload-free context identifying where an unsupported document came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaDocumentContext {
    InMemory,
    File(PathBuf),
}

/// Stable typed refusal for a well-formed document from an unsupported schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedSchemaVersion {
    pub family: SchemaFamily,
    pub observed: SchemaVersion,
    pub supported: SupportedSchemaVersions,
    pub document: SchemaDocumentContext,
}

impl fmt::Display for UnsupportedSchemaVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} document from {} declares unsupported schema version {}. ",
            self.family, self.document, self.observed
        )?;
        if self.observed > self.supported.maximum {
            write!(
                formatter,
                "This build reads up to {}. Use a runtime that supports {} or rebuild the inference metadata with schema_version '{}'",
                self.supported.maximum,
                self.observed,
                crate::SCHEMA_VERSION
            )
        } else {
            write!(
                formatter,
                "Rebuild the inference metadata with schema_version '{}' using the current exporter",
                crate::SCHEMA_VERSION
            )
        }
    }
}

impl std::error::Error for UnsupportedSchemaVersion {}

impl UnsupportedSchemaVersion {
    pub fn with_document(mut self, document: SchemaDocumentContext) -> Self {
        self.document = document;
        self
    }

    fn inference_metadata(observed: SchemaVersion) -> Self {
        Self {
            family: SchemaFamily::InferenceMetadata,
            observed,
            supported: SUPPORTED_SCHEMA_VERSIONS,
            document: SchemaDocumentContext::InMemory,
        }
    }
}

impl fmt::Display for SchemaDocumentContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InMemory => formatter.write_str("an in-memory source"),
            Self::File(path) => write!(formatter, "file '{}'", path.display()),
        }
    }
}

/// Version-gate error before typed document parsing.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SchemaVersionError {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Unsupported(UnsupportedSchemaVersion),
}

/// The current core schema version.
pub const SUPPORTED_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(2, 0);

/// Every inference-metadata schema version this build reads.
pub const SUPPORTED_SCHEMA_VERSIONS: SupportedSchemaVersions = SupportedSchemaVersions {
    minimum: SUPPORTED_SCHEMA_VERSION,
    maximum: SUPPORTED_SCHEMA_VERSION,
};

/// Parse a revision for comparison and diagnostics. Use [`gate`] for admission.
pub fn normalize(spelling: Option<&str>) -> Result<SchemaVersion, String> {
    let Some(raw) = spelling else {
        return Err(format!(
            "missing schema_version. Rebuild the inference metadata with schema_version '{}'",
            crate::SCHEMA_VERSION
        ));
    };
    let trimmed = raw.trim();
    let digits = trimmed.strip_prefix('v').unwrap_or(trimmed);
    let unreadable = || {
        format!(
            "schema_version '{raw}' is not a version this reader can compare. Rebuild the inference metadata with schema_version '{}'",
            crate::SCHEMA_VERSION
        )
    };
    if digits.is_empty() {
        return Err(unreadable());
    }
    let (major, minor) = match digits.split_once('.') {
        Some((major, minor)) => (major, minor),
        None => (digits, "0"),
    };
    let major: u32 = major.parse().map_err(|_| unreadable())?;
    let minor: u32 = minor.parse().map_err(|_| unreadable())?;
    Ok(SchemaVersion::new(major, minor))
}

/// Refuse a document this build does not support before `serde` sees it.
pub fn gate(spelling: Option<&str>) -> Result<SchemaVersion, SchemaVersionError> {
    let version = normalize(spelling).map_err(SchemaVersionError::Invalid)?;
    if version != SUPPORTED_SCHEMA_VERSION {
        return Err(SchemaVersionError::Unsupported(
            UnsupportedSchemaVersion::inference_metadata(version),
        ));
    }
    if spelling != Some(crate::SCHEMA_VERSION) {
        return Err(SchemaVersionError::Invalid(format!(
            "schema_version '{}' must use the canonical spelling '{}'",
            spelling.unwrap_or_default(),
            crate::SCHEMA_VERSION
        )));
    }
    Ok(version)
}

/// The declared `schema_version` of an untyped document.
pub fn declared_in(document: &serde_yaml::Value) -> Result<Option<&str>, String> {
    let Some(value) = document.get("schema_version") else {
        return Ok(None);
    };
    match value.as_str() {
        Some(spelling) => Ok(Some(spelling)),
        None => Err(format!(
            "schema_version must be a quoted string. Rebuild the inference metadata with schema_version '{}'",
            crate::SCHEMA_VERSION
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_canonical_wire_spelling_is_admitted() {
        assert_eq!(
            gate(Some(crate::SCHEMA_VERSION)).unwrap(),
            SUPPORTED_SCHEMA_VERSION
        );
        for spelling in [None, Some("2"), Some("2.0"), Some("v2.0"), Some(" v2")] {
            assert!(matches!(
                gate(spelling),
                Err(SchemaVersionError::Invalid(_))
            ));
        }
    }

    #[test]
    fn canonical_version_display() {
        assert_eq!(SchemaVersion::new(12, 34).to_string(), "v12.34");
        assert_eq!(SUPPORTED_SCHEMA_VERSION.to_string(), "v2.0");
    }

    #[test]
    fn unreadable_spelling_reports_expected_format() {
        let error = normalize(Some("latest")).expect_err("'latest' is not a version");
        assert!(
            error.contains("latest") && error.contains(crate::SCHEMA_VERSION),
            "{error}"
        );
        assert!(normalize(Some("v1.2.3")).is_err());
        assert!(normalize(Some("1.x")).is_err());
        assert!(normalize(Some("v")).is_err());
        assert!(normalize(Some("")).is_err());
    }

    #[test]
    fn unquoted_numeric_version_is_rejected() {
        let document: serde_yaml::Value =
            serde_yaml::from_str("schema_version: 1.1\n").expect("a tree");
        let error = declared_in(&document).expect_err("an unquoted version is a number");
        assert!(error.contains("quoted string"), "{error}");

        let absent: serde_yaml::Value = serde_yaml::from_str("model: {}\n").expect("a tree");
        assert_eq!(declared_in(&absent).expect("absence is readable"), None);
    }

    #[test]
    fn unsupported_minor_or_major_is_refused_before_serde() {
        let error = gate(Some("v2.1")).expect_err("v2.1 exceeds v2.0");
        assert!(error.to_string().contains("v2.1") && error.to_string().contains("v2.0"));

        let major = gate(Some("v3.0")).expect_err("v3.0 is a different major");
        assert!(matches!(
            major,
            SchemaVersionError::Unsupported(UnsupportedSchemaVersion {
                observed: SchemaVersion { major: 3, minor: 0 },
                ..
            })
        ));
    }
}
