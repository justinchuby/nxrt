use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_linear::validate_svm_classifier_transform;
use nxrt_ir::{
    DataType, Node, Shape, linear_classifier as classifier, linear_regressor as regressor,
    svm_classifier as svm_class, svm_regressor as svm,
};

use super::{
    Backend, DeviceGraph, diagnostic,
    lowering_binary::{ElementwiseOperation as Binary, Operation as BinaryOperation},
    ml_preprocess::feature_input,
    region::builder::{Builder, UnaryPrimitive as Unary, Value},
    region::word_cast_shader::{
        ADD_BINARY64, F32_BITS_TO_F64_WORDS, F64_WORDS_IS_POSITIVE, F64_WORDS_TO_F32_BITS,
        MULTIPLY_BINARY64,
    },
    score_shader::row_shader,
    word_buffer::{WordInput, with_word_output},
};

#[path = "ml_linear/f64_projection.rs"]
mod f64_projection;
#[path = "ml_linear/f64_rbf.rs"]
mod f64_rbf;
#[path = "ml_linear/svm_probability.rs"]
mod svm_probability;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain() == regressor::DOMAIN
        && matches!(
            node.op_type.as_str(),
            regressor::OP | classifier::OP | svm::OP | svm_class::OP
        )
        && opset >= 1
}

fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift ONNX-ML linear model: {detail}"))
}

struct ModelAttributes<'a> {
    coefficients: &'a [f32],
    intercepts: Option<&'a [f32]>,
    projection: Projection,
    labels: Option<&'a [i64]>,
    svm: Option<svm::Attributes<'a>>,
    svm_classifier: Option<svm_class::Attributes<'a>>,
    transform: regressor::Transform,
}

#[derive(Clone, Copy)]
enum Projection {
    Fixed { features: usize, targets: usize },
    BinaryWithoutIntercepts { coefficients: usize },
}

impl Projection {
    fn fixed_features(self) -> Option<usize> {
        match self {
            Self::Fixed { features, .. } => Some(features),
            Self::BinaryWithoutIntercepts { .. } => None,
        }
    }

    fn max_targets(self) -> usize {
        match self {
            Self::Fixed { targets, .. } => targets,
            Self::BinaryWithoutIntercepts { .. } => 2,
        }
    }

    fn resolve(self, width: usize) -> Result<usize> {
        match self {
            Self::Fixed { features, targets } if width == features => Ok(targets),
            Self::Fixed { features, .. } => Err(error(format_args!(
                "model requires {features} feature values per row, got {width}"
            ))),
            Self::BinaryWithoutIntercepts { coefficients } => {
                classifier::infer_binary_score_rows(coefficients, width).map_err(error)
            }
        }
    }
}

impl<'a> ModelAttributes<'a> {
    fn parse(node: &'a Node) -> Result<Self> {
        let model = if node.op_type == classifier::OP {
            let attrs = classifier::Attributes::parse(node).map_err(error)?;
            let classifier::Labels::Ints(labels) = attrs.labels else {
                return Err(error(
                    "LinearClassifier requires numeric INT64 class labels",
                ));
            };
            if !cfg!(target_endian = "little") {
                return Err(error(
                    "LinearClassifier labels require a little-endian device host",
                ));
            }
            let projection = match (attrs.features, attrs.scored_classes) {
                (Some(features), Some(targets)) => Projection::Fixed { features, targets },
                _ => Projection::BinaryWithoutIntercepts {
                    coefficients: attrs.coefficients.len(),
                },
            };
            Self {
                coefficients: attrs.coefficients,
                intercepts: attrs.intercepts,
                projection,
                labels: Some(labels),
                svm: None,
                svm_classifier: None,
                transform: attrs.transform,
            }
        } else if node.op_type == svm_class::OP {
            let attrs = svm_class::Attributes::parse(node).map_err(error)?;
            let classifier::Labels::Ints(labels) = attrs.labels else {
                return Err(error("SVMClassifier requires numeric INT64 class labels"));
            };
            validate_svm_classifier_transform(&attrs)?;
            if attrs.supports > 0 && attrs.probability.is_some() {
                svm_probability::validate_workspace(labels.len())?;
            }
            if !cfg!(target_endian = "little")
                || attrs.supports > LIMIT
                || attrs.support_vectors.len() > LIMIT
                || attrs.score_count > LIMIT
                || (attrs.supports > 0 && attrs.rho.len() > LIMIT / 4)
            {
                return Err(error(
                    "SVMClassifier geometry exceeds GPU limits or host is not little-endian",
                ));
            }
            Self {
                coefficients: attrs.coefficients,
                intercepts: None,
                projection: Projection::Fixed {
                    features: attrs.features,
                    targets: labels.len(),
                },
                labels: Some(labels),
                transform: attrs.transform,
                svm: None,
                svm_classifier: Some(attrs),
            }
        } else if node.op_type == svm::OP {
            let attrs = svm::Attributes::parse(node).map_err(error)?;
            if attrs.supports > LIMIT || attrs.support_vectors.len() > LIMIT {
                return Err(error(
                    "SVMRegressor support vectors exceed GPU indexing capacity",
                ));
            }
            Self {
                coefficients: attrs.coefficients,
                intercepts: None,
                projection: Projection::Fixed {
                    features: attrs.features,
                    targets: 1,
                },
                labels: None,
                transform: attrs.transform,
                svm: Some(attrs),
                svm_classifier: None,
            }
        } else {
            let attrs = regressor::Attributes::parse(node).map_err(error)?;
            Self {
                coefficients: attrs.coefficients,
                intercepts: attrs.intercepts,
                projection: Projection::Fixed {
                    features: attrs.features,
                    targets: attrs.targets,
                },
                labels: None,
                transform: attrs.transform,
                svm: None,
                svm_classifier: None,
            }
        };
        if model.projection.max_targets() > LIMIT
            || model.coefficients.len() > LIMIT
            || model.labels.is_some_and(|labels| labels.len() > LIMIT / 4)
        {
            return Err(error(
                "model coefficients or target count exceed GPU indexing capacity",
            ));
        }
        Ok(model)
    }

    fn width(&self) -> usize {
        self.svm_classifier.as_ref().map_or_else(
            || {
                self.labels
                    .map_or(self.projection.max_targets(), <[i64]>::len)
            },
            |model| model.score_count,
        )
    }

    fn f64_features(&self) -> F64Features {
        if self.labels.is_none() {
            let linear = self.svm.as_ref().is_none_or(|model| {
                model.supports == 0 || matches!(model.kind, svm::KernelKind::Linear)
            });
            let needs_transform = !matches!(self.transform, regressor::Transform::None)
                && !self.svm.as_ref().is_some_and(|model| model.one_class);
            if linear && !needs_transform {
                F64Features::WideProjection
            } else {
                F64Features::UnsupportedRegression
            }
        } else if self
            .svm_classifier
            .as_ref()
            .is_some_and(|model| model.supports != 0 && matches!(model.kind, svm::KernelKind::Rbf))
        {
            F64Features::RbfDeltas
        } else {
            F64Features::RoundBeforeProjection
        }
    }
}

#[derive(Clone, Copy)]
enum F64Features {
    RoundBeforeProjection,
    RbfDeltas,
    WideProjection,
    UnsupportedRegression,
}

const F64_PROJECTION: i32 = 5;

fn storage(dtype: DataType, f64_features: F64Features) -> Result<i32> {
    match dtype {
        DataType::Float32 => Ok(0),
        DataType::Int32 => Ok(1),
        DataType::Int64 if cfg!(target_endian = "little") => Ok(2),
        DataType::Float64 if cfg!(target_endian = "little") => match f64_features {
            F64Features::RoundBeforeProjection => Ok(3),
            F64Features::RbfDeltas => Ok(4),
            F64Features::WideProjection => Ok(F64_PROJECTION),
            F64Features::UnsupportedRegression => Err(error(
                "FP64 regression with a nonlinear support-vector kernel or a score transform requires a provider that preserves FP64 through those operations",
            )),
        },
        _ => Err(error(format_args!(
            "requires FP32, INT32, little-endian INT64, or supported little-endian FP64 features; use a provider preserving the input dtype for {dtype:?}"
        ))),
    }
}

const LIMIT: usize = (i32::MAX - 3) as usize;

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let attrs = ModelAttributes::parse(node)?;
    let ([shape], [dtype]) = (shapes, dtypes) else {
        return Err(error("requires one numeric input"));
    };
    let code = storage(*dtype, attrs.f64_features())?;
    if code == 4
        && let Some(svm) = attrs.svm_classifier.as_ref()
    {
        validate_geometry(svm.supports, svm.features, 0, code)?;
    }
    let (rows, features) = match shape.as_slice() {
        [features] => (Some(1), features),
        [rows, features] => (rows.as_static(), features),
        _ => {
            return Err(error(
                "requires rank-one [features] or rank-two [batch,features] input",
            ));
        }
    };
    let features = features
        .as_static()
        .or_else(|| attrs.projection.fixed_features());
    if let Some(features) = features {
        let targets = attrs.projection.resolve(features)?;
        if code == F64_PROJECTION {
            f64_projection::validate(
                rows,
                features,
                targets,
                attrs.svm.as_ref().map_or(0, |model| model.supports),
            )?;
        }
        validate_linear_transform(
            attrs.labels.is_some() && attrs.svm_classifier.is_none(),
            targets,
            attrs.transform as i32,
        )?;
    }
    if let Some(rows) = rows {
        if let Some(features) = features {
            validate_geometry(rows, features, attrs.width(), code)?;
            if let Some(svm) = attrs.svm_classifier.as_ref()
                && svm.supports > 0
            {
                validate_geometry(rows, features, svm.supports.max(svm.rho.len()), code)?;
            }
            if let Some(svm) = attrs.svm.as_ref() {
                validate_geometry(rows, features, svm.supports, code)?;
            }
        }
        validate_labels(rows, attrs.labels.is_some())?;
    }
    Ok(())
}

fn validate_linear_transform(
    linear_classifier: bool,
    targets: usize,
    transform: i32,
) -> Result<()> {
    if linear_classifier && targets == 1 && transform == regressor::Transform::Probit as i32 {
        return Err(error(
            "one-margin PROBIT is undefined; supply two explicit score rows or select a compatible score transform",
        ));
    }
    Ok(())
}

fn validate_geometry(rows: usize, features: usize, targets: usize, storage: i32) -> Result<()> {
    let input_limit = if matches!(storage, 2..=F64_PROJECTION) {
        LIMIT / 4
    } else {
        LIMIT
    };
    if rows.checked_mul(features).is_none_or(|n| n > input_limit)
        || rows.checked_mul(targets).is_none_or(|n| n > LIMIT)
    {
        return Err(error(
            "input or output exceeds GPU indexing capacity; reduce batch size",
        ));
    }
    Ok(())
}

fn validate_labels(rows: usize, classifier: bool) -> Result<()> {
    if classifier && rows > LIMIT / 4 {
        return Err(error("label output exceeds GPU indexing capacity"));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let attrs = ModelAttributes::parse(node)?;
    Ok(Box::new(LinearModel {
        f64_features: attrs.f64_features(),
        coefficients: attrs.coefficients.to_vec(),
        intercepts: attrs.intercepts.map(<[f32]>::to_vec),
        projection: attrs.projection,
        labels: attrs.labels.map(<[i64]>::to_vec),
        svm_classifier: attrs
            .svm_classifier
            .as_ref()
            .map(|model| SvmClassifierModel {
                supports: model.supports,
                scores: model.score_count,
                vectors: model.support_vectors.to_vec(),
                counts: if model.supports != 0 {
                    model
                        .vectors_per_class
                        .iter()
                        .map(|&count| count as i32)
                        .collect()
                } else {
                    Vec::new()
                },
                rho: model.rho.to_vec(),
                kind: model.kind as i32,
                parameters: model.parameters,
                probability: model
                    .probability
                    .map(|calibration| (calibration.a.to_vec(), calibration.b.to_vec())),
            }),
        svm: attrs.svm.as_ref().map(|model| SvmModel {
            supports: model.supports,
            vectors: model.support_vectors.to_vec(),
            kind: model.kind as i32,
            parameters: model.parameters,
            rho: model.rho,
            one_class: model.one_class,
        }),
        transform: attrs.transform as i32,
        backend,
        cache: Mutex::new(None),
    }))
}

struct SvmModel {
    supports: usize,
    vectors: Vec<f32>,
    kind: i32,
    parameters: [f32; 3],
    rho: f32,
    one_class: bool,
}

struct SvmClassifierModel {
    supports: usize,
    scores: usize,
    vectors: Vec<f32>,
    counts: Vec<i32>,
    rho: Vec<f32>,
    kind: i32,
    parameters: [f32; 3],
    probability: Option<(Vec<f32>, Vec<f32>)>,
}

struct LinearModel {
    f64_features: F64Features,
    coefficients: Vec<f32>,
    intercepts: Option<Vec<f32>>,
    projection: Projection,
    labels: Option<Vec<i64>>,
    svm: Option<SvmModel>,
    svm_classifier: Option<SvmClassifierModel>,
    transform: i32,
    backend: Arc<Backend>,
    cache: Mutex<Option<(Geometry, DeviceGraph)>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Geometry {
    rows: i32,
    features: i32,
    targets: i32,
    storage: i32,
}

impl Kernel for LinearModel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [input] = inputs else {
            return Err(error("requires one numeric input"));
        };
        let (labels, output) = match outputs {
            [output] if self.labels.is_none() => (None, output),
            [labels, output] if self.labels.is_some() => (Some(labels), output),
            _ => return Err(error("bind the model's label and prediction outputs")),
        };
        let width = self.svm_classifier.as_ref().map_or_else(
            || {
                self.labels
                    .as_ref()
                    .map_or(self.projection.max_targets(), Vec::len)
            },
            |model| model.scores,
        );
        let code = storage(input.dtype, self.f64_features)?;
        let (rows, features) = match *input.shape {
            [features] => (1, features),
            [rows, features] => (rows, features),
            _ => {
                return Err(error(
                    "requires rank-one [features] or rank-two [batch,features] input",
                ));
            }
        };
        let targets = self.projection.resolve(features)?;
        if code == F64_PROJECTION {
            f64_projection::validate(
                Some(rows),
                features,
                targets,
                self.svm.as_ref().map_or(0, |model| model.supports),
            )?;
        }
        validate_linear_transform(
            self.labels.is_some() && self.svm_classifier.is_none(),
            targets,
            self.transform,
        )?;
        if output.shape != [rows, width]
            || output.dtype != DataType::Float32
            || input.is_absent()
            || output.is_absent()
            || !input.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(error(format_args!(
                "bind a dense host input with {features} feature values per row and FP32 output [{rows},{width}]",
            )));
        }
        let count = input.validate()?;
        output.validate()?;
        validate_geometry(rows, features, width, code)?;
        if let Some(svm) = self.svm_classifier.as_ref()
            && svm.supports > 0
        {
            validate_geometry(rows, features, svm.supports.max(svm.rho.len()), code)?;
            if code == 4 {
                validate_geometry(svm.supports, features, 0, code)?;
            }
        }
        if let Some(svm) = self.svm.as_ref() {
            validate_geometry(rows, features, svm.supports, code)?;
        }
        validate_labels(rows, labels.is_some())?;
        if let Some(labels) = labels.as_ref() {
            if labels.shape != [rows]
                || labels.dtype != DataType::Int64
                || labels.is_absent()
                || !labels.is_contiguous()
                || !labels.device.is_host_accessible()
            {
                return Err(error(format_args!(
                    "bind contiguous host INT64 labels [{rows}]"
                )));
            }
            labels.validate()?;
        }
        if rows == 0 {
            return Ok(());
        }
        let bytes = if count == 0 {
            &[]
        } else {
            // SAFETY: validation established the full host byte extent.
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) }
        };
        let source = WordInput::new(bytes);
        let key = Geometry {
            rows: rows as i32,
            features: features as i32,
            targets: targets as i32,
            storage: code,
        };
        let mut error_buffer = [0; 1024];
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| error("compiled graph lock was poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                let handle = self.compile(key)?;
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut run = |destinations: &[*mut c_void]| -> Result<()> {
            // SAFETY: all validated, contiguous buffers cover their compiled ports.
            let status = unsafe {
                graph
                    .handle
                    .run(&[source.as_ptr().cast()], destinations, &mut error_buffer)
            };
            if status == 0 {
                Ok(())
            } else {
                Err(diagnostic("execute ONNX-ML linear model", &error_buffer))
            }
        };
        let output_bytes = output.byte_size();
        // SAFETY: the output views are validated and their buffers are distinct.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output_bytes, |destination| {
                if let Some(labels) = labels {
                    let bytes = labels.byte_size();
                    with_word_output(labels.data_ptr_mut::<u8>(), bytes, |label_destination| {
                        run(&[label_destination.cast(), destination.cast()])
                    })
                } else {
                    run(&[destination.cast()])
                }
            })
        }
    }
}

const LABEL_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  int selected = 0;
  float maximum = args.scores.Read(row, 0, 0, 0).x;
"#;

const LABEL_ARGMAX: &str = r#"
  for (int candidate = 1; candidate < args.scores.Channels(); ++candidate) {
    float4 block = args.scores.Read(row, 0, candidate / 4, 0);
    float score = block[candidate % 4];
    if (score > maximum) {
      maximum = score;
      selected = candidate;
    }
  }
"#;

const LABEL_FINISH: &str = r#"
  args.output.Write(args.labels.Read(selected, 0, 0, 0), row, 0, 0, 0);
}
"#;

const BINARY_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  float raw = args.src.Read(row, 0, 0, 0).x;
  float4 result = ucl::Init<float4>(0.0f);
"#;

const BINARY_LOGISTIC: &str = r#"
  result.x = 1.0f / (1.0f + exp(raw));
  result.y = 1.0f / (1.0f + exp(-raw));
"#;

const BINARY_COMPLEMENT: &str = r#"
  result.x = 1.0f - raw;
  result.y = raw;
"#;

const BINARY_FINISH: &str = r#"
  args.output.Write(result, row, 0, 0, 0);
}
"#;

impl LinearModel {
    fn compile(&self, geometry: Geometry) -> Result<crate::drift::HostExecutable> {
        let Geometry {
            rows,
            features,
            targets,
            storage,
        } = geometry;
        let mut builder = Builder::new(&self.backend.builder_api)?;
        if storage == F64_PROJECTION {
            let input = if features == 0 {
                builder.word_input([1; 4])?
            } else {
                builder.word_input([1, 1, rows * features, 2])?
            };
            let scores = f64_projection::emit(
                &mut builder,
                input,
                [rows, features, targets],
                &self.coefficients,
                self.intercepts.as_deref(),
                self.svm.as_ref(),
            )?;
            return builder.finish(&[scores]);
        }
        let input = if features == 0 {
            builder.float_input([1; 4])?
        } else if storage == 4 {
            builder.word_input([1, 1, rows * features, 2])?
        } else {
            feature_input(&mut builder, rows, features, storage)?
        };
        if let (Some(svm), Some(labels)) = (&self.svm_classifier, &self.labels) {
            let (chosen, scores) =
                self.compile_svm_classifier(&mut builder, input, geometry, svm, labels)?;
            return builder.finish(&[chosen, scores]);
        }
        if let Some(svm) = &self.svm {
            let (source, width) = if svm.supports == 0 {
                (input, features)
            } else {
                (
                    kernel_scores(
                        &mut builder,
                        input,
                        rows,
                        features,
                        &svm.vectors,
                        svm.supports as i32,
                        svm.kind,
                        svm.parameters,
                    )?,
                    svm.supports as i32,
                )
            };
            let scores = project(
                &mut builder,
                source,
                rows,
                width,
                1,
                &self.coefficients,
                Some(&[svm.rho]),
            )?;
            let scores = if svm.one_class {
                row_shader(
                    &mut builder,
                    scores,
                    None,
                    "result[lane] = value[lane] > 0.0f ? 1.0f : -1.0f;",
                )?
            } else {
                transform(&mut builder, scores, self.transform)?
            };
            return builder.finish(&[scores]);
        }
        let raw = project(
            &mut builder,
            input,
            rows,
            features,
            targets,
            &self.coefficients,
            self.intercepts.as_deref(),
        )?;
        let Some(labels) = self.labels.as_deref() else {
            let scores = transform(&mut builder, raw, self.transform)?;
            return builder.finish(&[scores]);
        };
        let selected = select_labels(&mut builder, raw, labels, targets, "")?;
        let scores = if targets == 1 {
            binary_scores(&mut builder, raw, self.transform, false)?
        } else {
            transform(&mut builder, raw, self.transform)?
        };
        builder.finish(&[selected, scores])
    }

    fn compile_svm_classifier(
        &self,
        builder: &mut Builder<'_>,
        input: Value,
        geometry: Geometry,
        svm: &SvmClassifierModel,
        labels: &[i64],
    ) -> Result<(Value, Value)> {
        let Geometry {
            rows,
            features,
            storage,
            ..
        } = geometry;
        let classes = labels.len() as i32;
        if svm.supports == 0 {
            let biases = vec![svm.rho[0]; labels.len()];
            let raw = project(
                builder,
                input,
                rows,
                features,
                classes,
                &self.coefficients,
                Some(&biases),
            )?;
            let threshold = if classes != 2 || svm.probability.is_some() {
                ""
            } else if self.coefficients.iter().all(|&weight| weight >= 0.0) {
                "if (maximum >= 0.5f) selected = 1;\n"
            } else {
                "if (maximum > 0.0f) selected = 1;\n"
            };
            let selected = select_labels(builder, raw, labels, classes, threshold)?;
            return Ok((selected, transform(builder, raw, self.transform)?));
        }
        let supports = svm.supports as i32;
        let kernel = if storage == 4 && features > 0 {
            let distance =
                f64_rbf::distances(builder, input, rows, features, supports, &svm.vectors)?;
            rbf_response(builder, distance, svm.parameters[0])?
        } else {
            kernel_scores(
                builder,
                input,
                rows,
                features,
                &svm.vectors,
                supports,
                svm.kind,
                svm.parameters,
            )?
        };
        let (selected, margins) = pairwise_votes(
            builder,
            kernel,
            &svm.counts,
            &self.coefficients,
            &svm.rho,
            labels,
        )?;
        let scores = if let Some((a, b)) = &svm.probability {
            let calibrated = svm_probability::emit(builder, margins, labels.len(), a, b)?;
            transform(builder, calibrated, self.transform)?
        } else if classes == 2 {
            binary_scores(builder, margins, self.transform, true)?
        } else {
            transform(builder, margins, self.transform)?
        };
        Ok((selected, scores))
    }
}

fn transform(builder: &mut Builder<'_>, data: Value, kind: i32) -> Result<Value> {
    match kind {
        1 => builder.unary(data, Unary::Sigmoid),
        2 => builder.softmax(data),
        3 => super::score_shader::softmax_zero(builder, data),
        4 => {
            let header = super::score_shader::probit_header();
            let cleanup = super::score_shader::PROBIT_CLEANUP;
            let code = format!("{header}\nNXRT_PROBIT(value[lane], result[lane]);\n{cleanup}");
            row_shader(builder, data, None, &code)
        }
        _ => Ok(data),
    }
}

const SQUARED_DISTANCES: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice_id = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice_id >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int prototype = 4 * slice_id + lane;
    if (prototype >= args.output.Channels()) continue;
    float distance = 0.0f;
    for (int channel = 0; channel < args.input.Channels(); ++channel) {
      float4 input_part = args.input.Read(row, 0, channel / 4, 0);
      float4 vector_part = args.vectors.Read(prototype, 0, channel / 4, 0);
      float diff = input_part[channel % 4] - vector_part[channel % 4];
      distance += diff * diff;
    }
    result[lane] = distance;
  }
  args.output.Write(result, row, 0, slice_id, 0);
}
"#;

const PAIRWISE_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice_id = ucl::GetGlobalId<2>();
  if (row >= args.margins.Width() || slice_id >= args.margins.Slices()) return;
  float4 margins = ucl::Init<float4>(0.0f);
  float4 wins = ucl::Init<float4>(0.0f);
  float4 offsets = args.rho.Read(0, 0, slice_id, 0);
  for (int lane = 0; lane < 4; ++lane) {
    int pair_index = slice_id * 4 + lane;
    if (pair_index >= args.margins.Channels()) continue;
    int4 pair_ids = args.pairs.Read(pair_index, 0, 0, 0);
    int4 first = args.ranges.Read(pair_ids.x, 0, 0, 0);
    int4 second = args.ranges.Read(pair_ids.y, 0, 0, 0);
    int4 a_words = ucl::Init<int4>(0);
    for (int side = 0; side < 2; ++side) {
      int4 range = side == 0 ? first : second;
      int coeff_row = side == 0 ? pair_ids.y - 1 : pair_ids.x;
      for (int k = range.x; k < range.y; ++k) {
        float4 values = args.kernel.Read(row, 0, k / 4, 0);
        float4 coeff = args.coefficients.Read(coeff_row, 0, k / 4, 0);
        float response = values[k % 4];
        float weight = coeff[k % 4];
        uint float_bits = ucl::Reinterpret<float, uint>(response * weight);
        uint lhs_bits = ucl::Reinterpret<float, uint>(response);
        uint rhs_bits = ucl::Reinterpret<float, uint>(weight);
        uint lhs_mag = lhs_bits & 0x7fffffffu;
        uint rhs_mag = rhs_bits & 0x7fffffffu;
        bool subnormal_lhs = lhs_mag != 0u && lhs_mag < 0x00800000u;
        bool subnormal_rhs = rhs_mag != 0u && rhs_mag < 0x00800000u;
        bool tiny_product = (float_bits & 0x7f800000u) == 0u && lhs_mag != 0u && rhs_mag != 0u;
        if (subnormal_lhs || subnormal_rhs || tiny_product) {
          int4 words;
          int4 factor;
          {
            uint float_bits = lhs_bits;
"#;

const PAIRWISE_FACTOR: &str = r#"
            words = b_words;
          }
          {
            uint float_bits = rhs_bits;
"#;

const PAIRWISE_MULTIPLY: &str = r#"
            factor = b_words;
          }
"#;

const PAIRWISE_PRODUCT: &str = r#"
          float_bits = narrowed;
        }
"#;

const PAIRWISE_BIAS: &str = r#"
        a_words = words;
      }
    }
    uint float_bits = ucl::Reinterpret<float, uint>(offsets[lane]);
"#;

const PAIRWISE_END: &str = r#"
    margins[lane] = ucl::Reinterpret<uint, float>(narrowed);
    wins[lane] = positive ? 1.0f : 0.0f;
  }
  args.margins.Write(margins, row, 0, slice_id, 0);
  args.wins.Write(wins, row, 0, slice_id, 0);
}
"#;

const VOTE: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  int selected = 0;
  int best = -1;
  for (int candidate = 0; candidate < args.ranges.Width(); ++candidate) {
    int votes = 0;
    for (int other = 0; other < args.ranges.Width(); ++other) {
      if (other == candidate) continue;
      int first = min(candidate, other);
      int second = max(candidate, other);
      int start = args.ranges.Read(first, 0, 0, 0).z;
      int pair_index = start + (second - first - 1);
      float4 wins = args.wins.Read(row, 0, pair_index / 4, 0);
      bool first_won = wins[pair_index % 4] > 0.0f;
      if (first_won == (candidate == first)) votes += 1;
    }
    if (votes > best) {
      best = votes;
      selected = candidate;
    }
  }
  args.output.Write(args.names.Read(selected, 0, 0, 0), row, 0, 0, 0);
}
"#;

fn project(
    builder: &mut Builder<'_>,
    input: Value,
    rows: i32,
    features: i32,
    columns: i32,
    weights: &[f32],
    bias: Option<&[f32]>,
) -> Result<Value> {
    let shape = [1, 1, rows, columns];
    if features == 0 {
        let fallback = vec![0.0; columns as usize];
        let bias = builder.float_constant([1, 1, 1, columns], bias.unwrap_or(&fallback))?;
        let bias = builder.tile(bias, shape)?;
        let input = builder.tile(input, shape)?;
        return builder.elementwise(Binary::Add, bias, input, shape);
    }
    let output = builder.fully_connected_ohwi(input, columns, weights)?;
    if let Some(bias) = bias {
        let bias = builder.float_constant([1, 1, 1, columns], bias)?;
        let bias = builder.tile(bias, shape)?;
        builder.elementwise(Binary::Add, output, bias, shape)
    } else {
        Ok(output)
    }
}

fn label_table(builder: &mut Builder<'_>, labels: &[i64]) -> Result<Value> {
    let words: Vec<_> = labels
        .iter()
        .flat_map(|&label| [label as i32, (label >> 32) as i32])
        .collect();
    builder.word_constant([1, 1, labels.len() as i32, 2], &words)
}

fn select_labels(
    builder: &mut Builder<'_>,
    scores: Value,
    labels: &[i64],
    targets: i32,
    threshold: &str,
) -> Result<Value> {
    let labels = label_table(builder, labels)?;
    let shader = [
        LABEL_START,
        if targets == 1 {
            "if (maximum > 0.0f) selected = 1;\n"
        } else {
            LABEL_ARGMAX
        },
        threshold,
        LABEL_FINISH,
    ]
    .concat();
    builder.named_word_shader(
        [(c"scores", scores), (c"labels", labels)],
        [1, 1, scores.shape()[2], 2],
        None,
        &shader,
    )
}

fn binary_scores(builder: &mut Builder<'_>, data: Value, kind: i32, svm: bool) -> Result<Value> {
    let pair = match kind {
        1 => BINARY_LOGISTIC,
        0 if svm => "result.x = -raw;\nresult.y = raw;\n",
        _ => BINARY_COMPLEMENT,
    };
    builder.named_shader(
        [(c"src", data)],
        [1, 1, data.shape()[2], 2],
        &[BINARY_START, pair, BINARY_FINISH].concat(),
    )
}

#[allow(clippy::too_many_arguments)]
fn kernel_scores(
    builder: &mut Builder<'_>,
    input: Value,
    rows: i32,
    features: i32,
    vectors: &[f32],
    supports: i32,
    kind: i32,
    [gamma, offset, degree]: [f32; 3],
) -> Result<Value> {
    let shape = [1, 1, rows, supports];
    let scores = if kind == 2 && features > 0 {
        let support = builder.float_constant([1, 1, supports, features], vectors)?;
        builder.named_shader(
            [(c"input", input), (c"vectors", support)],
            shape,
            SQUARED_DISTANCES,
        )?
    } else {
        project(builder, input, rows, features, supports, vectors, None)?
    };
    if kind == 0 {
        return Ok(scores);
    }
    if kind == 2 {
        return rbf_response(builder, scores, gamma);
    }
    let gamma = builder.float_constant([1; 4], &[gamma])?;
    let gamma = builder.tile(gamma, shape)?;
    let scores = builder.elementwise(Binary::Mul, scores, gamma, shape)?;
    let offset = builder.float_constant([1; 4], &[offset])?;
    let offset = builder.tile(offset, shape)?;
    let scores = builder.elementwise(Binary::Add, scores, offset, shape)?;
    if kind == 1 {
        let exponent = builder.float_constant([1; 4], &[degree])?;
        builder.broadcast_binary(
            BinaryOperation::from_opcode(3).map_err(error)?,
            scores,
            exponent,
            shape,
        )
    } else {
        builder.unary(scores, Unary::Tanh)
    }
}

fn rbf_response(builder: &mut Builder<'_>, distance: Value, gamma: f32) -> Result<Value> {
    let shape = distance.shape();
    let gamma = builder.float_constant([1; 4], &[-gamma])?;
    let gamma = builder.tile(gamma, shape)?;
    let exponent = builder.elementwise(Binary::Mul, distance, gamma, shape)?;
    builder.unary(exponent, Unary::Exp)
}

fn pairwise_votes(
    builder: &mut Builder<'_>,
    kernel: Value,
    counts: &[i32],
    coefficients: &[f32],
    biases: &[f32],
    labels: &[i64],
) -> Result<(Value, Value)> {
    let [_, _, rows, supports] = kernel.shape();
    let classes = labels.len() as i32;
    let pair_count = biases.len() as i32;
    let mut ranges = Vec::with_capacity(labels.len() * 3);
    let mut pairs = Vec::with_capacity(biases.len() * 2);
    let mut start = 0;
    for (first, &count) in counts.iter().enumerate() {
        let first = first as i32;
        let next = start + count;
        ranges.extend([start, next, (pairs.len() / 2) as i32]);
        start = next;
        for second in first + 1..classes {
            pairs.extend([first, second]);
        }
    }
    let ranges = builder.word_constant([1, 1, classes, 3], &ranges)?;
    let pairs = builder.word_constant([1, 1, pair_count, 2], &pairs)?;
    let coefficients = builder.float_constant([1, 1, classes - 1, supports], coefficients)?;
    let biases = builder.float_constant([1, 1, 1, pair_count], biases)?;
    let names = label_table(builder, labels)?;
    let shape = [1, 1, rows, pair_count];
    // Float32 products round before an ordered binary64 sum. The exact widened
    // product also lets the software path retain denormals on flushing devices.
    let code = [
        PAIRWISE_START,
        F32_BITS_TO_F64_WORDS,
        PAIRWISE_FACTOR,
        F32_BITS_TO_F64_WORDS,
        PAIRWISE_MULTIPLY,
        MULTIPLY_BINARY64,
        F64_WORDS_TO_F32_BITS,
        PAIRWISE_PRODUCT,
        F32_BITS_TO_F64_WORDS,
        ADD_BINARY64,
        PAIRWISE_BIAS,
        F32_BITS_TO_F64_WORDS,
        ADD_BINARY64,
        F64_WORDS_IS_POSITIVE,
        F64_WORDS_TO_F32_BITS,
        PAIRWISE_END,
    ]
    .concat();
    let scores = builder.multi_output_shader(
        &[
            (c"kernel", kernel),
            (c"ranges", ranges),
            (c"pairs", pairs),
            (c"coefficients", coefficients),
            (c"rho", biases),
        ],
        &[(c"margins", shape), (c"wins", shape)],
        [rows, 1, (pair_count + 3) / 4],
        &code,
    )?;
    let [margins, wins] = scores.as_slice() else {
        return Err(error(
            "pairwise SVM shader did not emit margins and vote flags",
        ));
    };
    let choices = builder.named_word_shader(
        [(c"wins", *wins), (c"ranges", ranges), (c"names", names)],
        [1, 1, rows, 2],
        None,
        VOTE,
    )?;
    Ok((choices, *margins))
}
