//! Portable inference programs. Wire definitions are inert until checked.
//! No registered driver or graph is consulted during structural validation.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type Names<T> = BTreeMap<String, T>;
pub type Parameters = Names<serde_json::Value>;

mod acceptance;
pub use acceptance::GraphAcceptance;
mod assets;
pub mod audio;
pub mod builder;
mod check;
pub mod prompts;
pub use check::contract as validate_contract;
pub mod ctc;
pub mod embedding;
mod endpoints;
pub use endpoints::{DECISION_SET, DecisionSetBinding, DecisionSetResults, TOOLS, ToolBinding};
pub mod text_decision;
pub const PROMPTABLE_SEGMENTATION: &str = "pkg.nxrt.promptable_segmentation@1";
pub const SPECULATION: &str = "pkg.nxrt.speculation@1";
pub mod feedback;
pub mod generation;
mod parse;
pub mod resolve;
mod scope;
pub use check::{CheckedDocument, Limits};
pub use parse::{discover, parse};
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub schema_version: Revision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    pub programs: Names<Program>,
    #[serde(default)]
    pub components: Names<Component>,
    #[serde(default)]
    pub functions: Names<Function>,
    #[serde(default)]
    pub state: Names<Slot>,
    #[serde(default)]
    pub groups: Names<Group>,
    #[serde(default)]
    pub interfaces: Names<Interface>,
    #[serde(default)]
    pub extensions: Names<Extension>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Slot {
    pub r#type: String,
    pub initial: Initial,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub members: Vec<String>,
    #[serde(default)]
    pub fork: bool,
    #[serde(default)]
    pub recover_with: Vec<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StatePort {
    pub input: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub successor: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Program {
    pub inputs: Names<Input>,
    pub outputs: Names<Output>,
    pub body: Vec<Step>,
    #[serde(default)]
    pub constants: Names<Constant>,
    #[serde(default)]
    pub publication: Publication,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TensorType {
    pub dtype: Dtype,
    pub shape: Vec<Dim>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub dtype: Dtype,
    pub shape: Vec<Dim>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Scalar>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub present_as: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Constant {
    pub dtype: Dtype,
    pub shape: Vec<Dim>,
    pub fill: Scalar,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub dtype: Dtype,
    pub shape: Vec<Dim>,
    #[serde(default)]
    pub family: Family,
    #[serde(default)]
    pub optional: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Interface {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub programs: Option<Names<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs: Option<Names<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outputs: Option<Names<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Parameters>,
    #[serde(default)]
    pub requirement: Requirement,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Extension {
    pub parameters: Parameters,
    #[serde(default = "required")]
    pub requirement: Requirement,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Function {
    pub inputs: Names<TensorType>,
    pub outputs: Names<Output>,
    #[serde(default)]
    pub returns: Names<Return>,
    #[serde(default)]
    pub components: Names<Formal>,
    pub body: Vec<Step>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Return {
    pub source: String,
    pub r#type: TensorType,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Formal {
    pub inputs: Names<TensorType>,
    pub outputs: Names<TensorType>,
    #[serde(default)]
    pub slots: Names<FormalSlot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FormalSlot {
    pub r#type: String,
    pub successor: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Invoke {
    pub component: String,
    pub inputs: Names<Operand>,
    pub outputs: Names<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Call {
    pub function: String,
    #[serde(default)]
    pub components: Names<Binding>,
    pub inputs: Names<Operand>,
    pub outputs: Names<String>,
    #[serde(default)]
    pub returns: Names<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Branch {
    pub when: Operand,
    pub then: Vec<Step>,
    pub r#else: Vec<Step>,
    #[serde(default)]
    pub results: Names<[Operand; 2]>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Loop {
    #[serde(default)]
    pub setup: Vec<Step>,
    pub limit: Operand,
    pub r#while: Operand,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<String>,
    #[serde(default)]
    pub carry: Names<Carry>,
    pub body: Vec<Step>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Carry {
    pub initial: Operand,
    pub next: Operand,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<Bound>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Bound {
    pub axis: usize,
    pub max: Operand,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Emit {
    pub output: String,
    #[serde(default)]
    pub mode: Mode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Operand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Parameters>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Copy, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Revision {
    V3,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Copy, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Initial {
    Required,
    Empty,
    Zero,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Copy, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Requirement {
    #[default]
    Optional,
    Required,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Copy, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    #[default]
    Materialized,
    Events,
    Revisions,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Copy, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Replace,
    Append,
    Event,
    Retract,
    Finalize,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Copy, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Publication {
    #[default]
    CommitOnly,
    ProvisionalRevisions,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Copy, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Dtype {
    Float32,
    Float64,
    Float16,
    Bfloat16,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Int8,
    Int16,
    Int32,
    Int64,
    String,
    Bool,
    Complex64,
    Complex128,
    Float8e4m3fn,
    Float8e4m3fnuz,
    Float8e5m2,
    Float8e5m2fnuz,
    Uint4,
    Int4,
    Float4e2m1,
    Float8e8m0,
    Uint2,
    Int2,
}
fn required() -> Requirement {
    Requirement::Required
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum Component {
    Graph {
        graph: String,
        #[serde(default)]
        slots: Names<StatePort>,
    },
    Host {
        host: String,
        #[serde(default)]
        parameters: Parameters,
        #[serde(default)]
        slots: Names<StatePort>,
    },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum Binding {
    Name(String),
    Bound {
        component: String,
        slots: Names<String>,
    },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Dim {
    Fixed(u64),
    Symbol(String),
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Scalar {
    Boolean(bool),
    Number(serde_json::Number),
    Text(String),
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum Operand {
    Name(String),
    Boolean(bool),
    Number(serde_json::Number),
    Text { literal: String },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    Sequence(Vec<Step>),
    Invoke(Invoke),
    Branch(Branch),
    Loop(Loop),
    Emit(Emit),
    Call(Call),
}
