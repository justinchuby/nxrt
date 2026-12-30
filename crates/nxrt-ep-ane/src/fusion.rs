//! Provider-local diagnostic descriptors for passes and direct compiler choices.
nxrt_optimizer::fusion_rules! {
    Rules, "ane", false;
    AneFuseActivatedProjectionPair, "FuseActivatedProjectionPair", "private";
    AneFusePackedProjectionBoundaries, "FusePackedProjectionBoundaries", "private";
    AneCompiler, "AneCompiler", "opaque";
}
