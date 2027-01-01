use super::*;
use crate::MetadataError;
use std::collections::BTreeSet as Set;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub source_bytes: usize,
    pub expanded_steps: usize,
    pub nesting: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            source_bytes: 16 << 20,
            expanded_steps: 65536,
            nesting: 32,
        }
    }
}

/// Structural proof only. Graph signatures, registered capabilities and
/// live capacity must still be resolved before invoking an entry.
#[derive(Clone, Debug)]
pub struct CheckedDocument {
    doc: Document,
    acceptance: Names<GraphAcceptance>,
    owners: Names<String>,
    requirements: Names<super::scope::Requirements>,
    assets: Names<String>,
}
impl CheckedDocument {
    pub fn graph_acceptance(&self, key: &str) -> Option<&GraphAcceptance> {
        self.acceptance.get(key)
    }
    pub fn document(&self) -> &Document {
        &self.doc
    }
    /// Document-relative resource names and their first declaring field.
    /// Graph-relative external weight references remain with the graph.
    pub fn assets(&self) -> &Names<String> {
        &self.assets
    }
    pub fn expanded_steps(&self, program: &str) -> Option<usize> {
        self.requirements.get(program).map(|r| r.steps)
    }
    pub(super) fn hosts(&self, program: &str) -> &[String] {
        &self.requirements[program].hosts
    }
    /// Checkpoint, restore and fork all use this directed closure. A singleton
    /// outside any group never gains fork permission from a caller.
    pub fn recovery_slots(&self, slot: &str, fork: bool) -> Result<Set<&str>, MetadataError> {
        let Some((key, _)) = self.doc.state.get_key_value(slot) else {
            return Err(error(format!(
                "unknown slot {slot:?}, select a declared state slot"
            )));
        };
        let Some(group) = self.owners.get(slot) else {
            if fork {
                return Err(error(format!(
                    "cannot fork ungrouped slot {slot:?}, declare a group with fork permission"
                )));
            }
            return Ok(Set::from([key.as_str()]));
        };
        let mut seen = Set::new();
        let mut todo = vec![group];
        let mut slots = Set::new();
        while let Some(name) = todo.pop() {
            if !seen.insert(name) {
                continue;
            }
            let g = &self.doc.groups[name];
            if fork && !g.fork {
                return Err(error(format!(
                    "cannot fork slot {slot:?}: group {name:?} denies fork, check every outgoing dependency"
                )));
            }
            slots.extend(g.members.iter().map(String::as_str));
            todo.extend(&g.recover_with);
        }
        Ok(slots)
    }
}
pub(super) fn error(reason: impl Into<String>) -> MetadataError {
    MetadataError::Parse(reason.into())
}
type ResultOf<T> = Result<T, MetadataError>;
fn qualified(name: &str) -> bool {
    name.rsplit_once('.')
        .is_some_and(|(ns, id)| !ns.is_empty() && !id.is_empty())
        && !name.chars().any(char::is_whitespace)
}
pub fn contract(id: &str) -> ResultOf<()> {
    if !id.split_once('@').is_some_and(|(n, v)| {
        qualified(n) && !v.is_empty() && !v.contains('@') && !v.chars().any(char::is_whitespace)
    }) {
        return Err(error(format!(
            "invalid identity {id:?}, specify an exact namespace.name@revision"
        )));
    }
    Ok(())
}

/// Builder-supplied JSON must obey the same scalar and key rules as parsed
/// parameters. An absent setting is omitted before the product is sealed.
pub(super) fn check_parameters(parameters: &Parameters, field: &str) -> ResultOf<()> {
    use serde_json::Value;
    fn visit(value: &Value, depth: usize) -> ResultOf<()> {
        if depth > 96 {
            return Err(error("parameter nesting exceeds 96"));
        }
        match value {
            Value::Null => return Err(error("omit absent fields instead of supplying null")),
            Value::Object(map) => {
                for (k, v) in map {
                    if k.is_empty() {
                        return Err(error("parameter keys must be nonempty"));
                    }
                    visit(v, depth + 1).map_err(|e| error(format!("{k}: {e}")))?;
                }
            }
            Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    visit(item, depth + 1).map_err(|e| error(format!("[{i}]: {e}")))?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    for (key, value) in parameters {
        if key.is_empty() {
            return Err(error(format!("{field}: parameter keys must be nonempty")));
        }
        visit(value, 1).map_err(|e| error(format!("{field}.parameters.{key}: {e}")))?;
    }
    Ok(())
}

impl Document {
    pub fn check(self, limits: Limits) -> ResultOf<CheckedDocument> {
        if self.programs.is_empty() {
            return Err(error("programs is empty, supply at least one entry"));
        }
        if let Some(name) = &self.default {
            self.entry(name)?;
        }
        let mut owners = Names::new();
        for (id, slot) in &self.state {
            if !qualified(&slot.r#type) {
                return Err(error(format!(
                    "state.{id}: supply a qualified opaque type with domain.name"
                )));
            }
        }
        for (name, g) in &self.groups {
            if g.members.is_empty() {
                return Err(error(format!("groups.{name}: declare at least one member")));
            }
            for member in &g.members {
                if !self.state.contains_key(member)
                    || owners.insert(member.clone(), name.clone()).is_some()
                {
                    return Err(error(format!(
                        "groups.{name}: slot {member:?} must be declared and listed only once"
                    )));
                }
            }
            for target in &g.recover_with {
                if !self.groups.contains_key(target) {
                    return Err(error(format!(
                        "groups.{name}: declare recovery group {target:?}"
                    )));
                }
            }
        }
        for (id, component) in &self.components {
            if let Component::Graph { graph, .. } = component
                && !crate::schema::is_package_artifact_path(graph)
            {
                return Err(error(format!(
                    "components.{id}: graph {graph:?} must be package-relative without traversal"
                )));
            }
            if let Component::Host {
                host, parameters, ..
            } = component
            {
                contract(host)?;
                check_parameters(parameters, &format!("components.{id}"))?;
            }
            let mut inputs = Set::new();
            let mut outputs = Set::new();
            for (key, port) in component.slots() {
                if !self.state.contains_key(key)
                    || port.input.is_empty()
                    || !inputs.insert(&port.input)
                    || port
                        .successor
                        .as_ref()
                        .is_some_and(|s| s.is_empty() || !outputs.insert(s))
                {
                    return Err(error(format!(
                        "components.{id}.slots.{key}: declare the slot and use unique input and successor ports"
                    )));
                }
            }
        }
        for (id, extension) in &self.extensions {
            contract(id)?;
            check_parameters(&extension.parameters, &format!("extensions.{id}"))?;
        }
        let mut acceptance = Names::new();
        for (id, view) in &self.interfaces {
            if let Some(parameters) = &view.parameters {
                check_parameters(parameters, &format!("interfaces.{id}"))?;
            }
            self.check_view(view)
                .and_then(|()| {
                    if view.contract.as_deref() == Some(SPECULATION) && view.program.is_some() {
                        let binding = GraphAcceptance::read(view, &self.programs)?;
                        binding.check_components(&self)?;
                        acceptance.insert(id.clone(), binding);
                    }
                    Ok(())
                })
                .map_err(|e| error(format!("interfaces.{id}: {e}")))?;
        }
        let requirements = super::scope::validate(&self, limits)?;
        let assets = super::assets::collect(&self)?;
        Ok(CheckedDocument {
            acceptance,
            assets,
            doc: self,
            owners,
            requirements,
        })
    }

    fn entry(&self, name: &str) -> ResultOf<&Program> {
        self.programs.get(name).ok_or_else(|| {
            error(format!(
                "program {name:?} is missing, select a declared entry"
            ))
        })
    }

    fn check_view(&self, view: &Interface) -> ResultOf<()> {
        if view.contract.as_deref() == Some(ctc::CONTRACT) {
            ctc::Ctc::bind(view, &self.programs)?;
        }
        if view.contract.as_deref() == Some(audio::CONTRACT) {
            audio::Audio::from_interface(view, &self.programs)?;
        }
        if view.contract.as_deref() == Some(crate::application::REGULAR_GRID) {
            crate::application::ApplicationProgram::from_interface(view, &self.programs)
                .map_err(error)?;
        }
        if view.contract.as_deref() == Some(feedback::CONTRACT) {
            feedback::Feedback::decode(view, &self.programs)?;
            if let Some(roles) = &view.programs {
                for role in roles.values() {
                    if let Some(Step::Invoke(call)) = self.entry(role)?.body.first()
                        && !matches!(self.components.get(&call.component),Some(Component::Graph{slots,..}) if slots.is_empty())
                    {
                        return Err(error(format!(
                            "program {role}: bind a tensor-only graph for direct feedback"
                        )));
                    }
                }
            }
        }
        if let Some(id) = &view.contract {
            contract(id)?
        } else if view.parameters.is_some() {
            return Err(error("parameters require a versioned driver contract"));
        }
        let roles = match (&view.program, &view.programs) {
            (Some(name), None) => {
                self.entry(name)?;
                None
            }
            (None, Some(roles)) if view.contract.is_some() && !roles.is_empty() => {
                for (role, name) in roles {
                    if role.is_empty() || role.contains('.') {
                        return Err(error(format!(
                            "use a nonempty role without dots instead of {role:?}"
                        )));
                    }
                    self.entry(name)?;
                }
                Some(roles)
            }
            _ => {
                return Err(error(
                    "select one program or bind named programs with a driver contract",
                ));
            }
        };
        for (input, bindings) in [(true, &view.inputs), (false, &view.outputs)] {
            let Some(map) = bindings else { continue };
            let mut seen = Set::new();
            for target in map.values() {
                let (program, port) = if let Some(roles) = roles {
                    let (role, port) = target
                        .split_once('.')
                        .ok_or_else(|| error(format!("qualify {target:?} as role.port")))?;
                    (
                        self.entry(
                            roles
                                .get(role)
                                .ok_or_else(|| error(format!("declare role {role:?}")))?,
                        )?,
                        port,
                    )
                } else {
                    (
                        self.entry(view.program.as_deref().unwrap_or_default())?,
                        target.as_str(),
                    )
                };
                let exists = if input {
                    program.inputs.contains_key(port)
                } else {
                    program.outputs.contains_key(port)
                };
                if !exists || !seen.insert(target) {
                    return Err(error(format!(
                        "target {target:?} must bind a unique public {} port",
                        if input { "input" } else { "output" }
                    )));
                }
            }
            if view.contract.is_none() {
                let program = self.entry(view.program.as_deref().unwrap_or_default())?;
                let count = if input {
                    program.inputs.len()
                } else {
                    program.outputs.len()
                };
                if map.len() != count {
                    return Err(error(format!(
                        "direct projection must bind all {count} {} ports exactly once",
                        if input { "input" } else { "output" }
                    )));
                }
            }
        }
        Ok(())
    }
}
impl Component {
    pub fn slots(&self) -> &Names<StatePort> {
        match self {
            Self::Graph { slots, .. } | Self::Host { slots, .. } => slots,
        }
    }
}

/// A literal acquires its scalar type from the declaration. Integer formats
/// never truncate a floating value or wrap an out-of-range integer.
impl Dtype {
    pub fn accepts(self, value: &Scalar) -> bool {
        use Dtype::*;
        let Scalar::Number(n) = value else {
            return matches!(
                (self, value),
                (Bool, Scalar::Boolean(_)) | (String, Scalar::Text(_))
            );
        };
        let signed = |bits: u32| {
            n.as_i64().is_some_and(|i| {
                let half = 1_i128 << (bits - 1);
                (-half..half).contains(&i128::from(i))
            })
        };
        let unsigned = |bits: u32| n.as_u64().is_some_and(|i| u128::from(i) < (1_u128 << bits));
        match self {
            Bool | String => false,
            Int2 => signed(2),
            Int4 => signed(4),
            Int8 => signed(8),
            Int16 => signed(16),
            Int32 => signed(32),
            Int64 => signed(64),
            Uint2 => unsigned(2),
            Uint4 => unsigned(4),
            Uint8 => unsigned(8),
            Uint16 => unsigned(16),
            Uint32 => unsigned(32),
            Uint64 => unsigned(64),
            dtype => {
                let Some(x) = n.as_f64().map(f64::abs) else {
                    return false;
                };
                let max = match dtype {
                    Float4e2m1 => 6.,
                    Float8e4m3fn => 448.,
                    Float8e4m3fnuz => 240.,
                    Float8e5m2 | Float8e5m2fnuz => 57344.,
                    Float8e8m0 => {
                        return n.as_f64().is_some_and(|x| {
                            x > 0. && x.log2().fract() == 0. && x.log2().abs() <= 127.
                        });
                    }
                    Float16 => 65504.,
                    Bfloat16 => f64::from(f32::from_bits(0x7f7f0000)),
                    Float32 | Complex64 => f64::from(f32::MAX),
                    _ => f64::MAX,
                };
                x <= max
            }
        }
    }
}

impl CheckedDocument {
    /// Serialize a loose ONNX declaration for one named graph. Multi-graph
    /// products must use the complete package writer.
    pub fn single_graph_json(&self, key: &str, filename: &str) -> ResultOf<String> {
        let limits = Limits::default();
        let doc = self.relocated(
            &Names::from([(key.to_owned(), filename.to_owned())]),
            limits,
        )?;
        let json =
            serde_json::to_string_pretty(doc.document()).map_err(|e| error(e.to_string()))?;
        if json.len() > limits.source_bytes {
            return Err(error(
                "embedded declaration exceeds the portable limit, reduce the declaration",
            ));
        }
        Ok(json)
    }

    /// Rebind only graph paths, requiring all component identities exactly
    /// once. This invalidates previously resolved evidence by construction.
    pub fn relocated(&self, paths: &Names<String>, limits: Limits) -> ResultOf<Self> {
        let mut doc = self.document().clone();
        let mut seen = Set::new();
        for (key, component) in &mut doc.components {
            if let Component::Graph { graph, .. } = component {
                let path = paths.get(key).ok_or_else(|| {
                    error(format!(
                        "missing graph path for {key}, bind all graph components"
                    ))
                })?;
                if !seen.insert(path.to_ascii_lowercase()) {
                    return Err(error(format!(
                        "graph path {path} collides, use a distinct member for {key}"
                    )));
                }
                graph.clone_from(path);
            }
        }
        if seen.len() != paths.len() {
            return Err(error(
                "bind only declared graph components, remove extra destination paths",
            ));
        }
        doc.check(limits)
    }
}
