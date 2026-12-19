//! Shared GroupNormalization capability guard for native EP implementations.

use nxrt_ir::Node;

pub const CUDA_SOURCE: &str = include_str!("group_normalization_device.h");
pub const HIP_SOURCE: &str = concat!(
    "#define NXRT_GROUP_HIP 1\n",
    include_str!("pack_f64_device.h"),
    include_str!("group_normalization_device.h"),
    "\0",
);

/// Read the stage-one precision declaration, or `None` for the legacy input-typed schema.
pub fn declared_stash_type(node: &Node, opset: u64) -> Result<Option<i64>, String> {
    if opset < 21 {
        return Ok(None);
    }
    match node.attr("stash_type") {
        None => Ok(Some(1)),
        Some(attribute) => attribute.as_int().map(Some).ok_or_else(|| {
            "GroupNormalization stash_type must be an integer; use FLOAT stash_type=1".into()
        }),
    }
}

/// Reject unsupported accumulation precision on providers that only implement FLOAT.
pub fn unsupported_stash(node: &Node, opset: u64) -> Option<String> {
    let stash = match declared_stash_type(node, opset) {
        Ok(Some(stash)) => stash,
        Ok(None) => return None,
        Err(reason) => return Some(reason),
    };
    (stash != 1).then(|| format!(
        "GroupNormalization stash_type={stash} is unsupported by this EP (only FLOAT stash_type=1 is implemented); retain the source opset or choose an EP that supports the requested accumulation precision"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId};

    #[test]
    fn group_normalization_stash_is_opset_gated_and_actionable() {
        let mut node = Node::new(NodeId(0), "GroupNormalization", vec![], vec![]);
        assert!(unsupported_stash(&node, 18).is_none());
        assert!(unsupported_stash(&node, 21).is_none());
        for stash in [0, 10, 11] {
            node.attributes
                .insert("stash_type".into(), Attribute::Int(stash));
            assert!(unsupported_stash(&node, 20).is_none());
            let reason = unsupported_stash(&node, 21).unwrap();
            assert!(reason.contains(&format!("stash_type={stash}")));
            assert!(reason.contains("only FLOAT stash_type=1"));
        }
        node.attributes
            .insert("stash_type".into(), Attribute::Int(1));
        assert!(unsupported_stash(&node, 29).is_none());
        node.attributes
            .insert("stash_type".into(), Attribute::String(b"FLOAT".to_vec()));
        assert!(
            unsupported_stash(&node, 21)
                .unwrap()
                .contains("must be an integer")
        );
    }
}
