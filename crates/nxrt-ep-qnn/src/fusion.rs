//! Provider-local diagnostic descriptors for passes and direct compiler choices.
nxrt_optimizer::fusion_rules! {
    Rules, "qnn", false;
    QnnCompile, "qnn_graph_compile", "required";
    QnnQdqMatMul, "QnnQdqMatMul", "compiler";
    QnnQdqSplit, "QnnQdqSplit", "compiler";
    QnnQdqResidual, "QnnQdqResidual", "family";
    QnnQdqActivationMatMul, "QnnQdqActivationMatMul", "compiler", ("qnn", "QnnQdqMatMul");
    QnnQdqBinary, "QnnQdqBinary", "compiler", ("qnn", "QnnQdqResidual");
    QnnQdqBias, "QnnQdqBias", "compiler", ("qnn", "QnnQdqResidual");
    QnnQdqConcat, "QnnQdqConcat", "compiler", ("qnn", "QnnQdqResidual");
    QnnQdqReshape, "QnnQdqReshape", "compiler", ("qnn", "QnnQdqResidual");
    QnnQdqUnary, "QnnQdqUnary", "compiler", ("qnn", "QnnQdqResidual");
    QnnHtpVendorOptimizer, "QnnHtpVendorOptimizer", "opaque";
}
