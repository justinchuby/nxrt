use super::*;
use nxrt_ep_api::Result as EpResult;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    DataType::Float32,
    Graph, Node, NodeId,
    state::{self, FixedBundleFeedback},
    static_shape,
};

const LIMIT: FeedbackCapacity = FeedbackCapacity {
    banks: 2,
    lanes: 1,
    max_buffer_bytes: 32,
};
const STORAGE: FeedbackStorage = FeedbackStorage {
    banks: 2,
    lanes: 1,
    state_bytes: 16,
    bank_bytes: 32,
    staging_bytes: 0,
};

fn source() -> NativeStateGraph {
    let mut g = Graph::new();
    g.ir_version = Some(14);
    g.set_opset_import("", 29);
    g.set_opset_import(state::DOMAIN, state::VERSION);
    let [prior, next] = ["prior", "next"].map(|name| {
        let id = g.create_named_value(name, Float32, vec![]);
        g.value_mut(id)
            .set_declared_type(Some(state::bundle_type()));
        id
    });
    let shape = static_shape([4]);
    let x = g.create_value(Float32, shape.clone());
    let y = g.create_value(Float32, shape.clone());
    let spec = state::BundleSpec {
        schema: "counter.v1".into(),
        fields: vec![state::BundleField {
            name: "x".into(),
            dtype: Float32,
            shape,
        }],
    };
    g.add_input(prior);
    g.add_output(next);
    g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    for n in [
        Node::new(NodeId(0), "StateRead", vec![Some(prior)], vec![x]),
        Node::new(
            NodeId(0),
            "StateReplace",
            vec![Some(prior), Some(y)],
            vec![next],
        ),
    ] {
        let mut n = n.with_domain(state::DOMAIN);
        n.attributes.extend(spec.attributes());
        g.insert_node(n);
    }
    NativeStateGraph::new(g, &[]).unwrap()
}

enum Offer {
    Decline,
    Fail,
    Bind(FeedbackStorage),
    Unreachable,
}

impl FixedBundleCompiler for Offer {
    fn probe(&self, graph: &FixedBundleFeedback, capacity: FeedbackCapacity) -> StateSupport {
        assert_eq!(graph.links, [(0, 0)]);
        assert_eq!(capacity.max_buffer_bytes, LIMIT.max_buffer_bytes);
        match self {
            Self::Decline => StateSupport::Decline("no resident storage"),
            Self::Unreachable => panic!("continued probing after acceptance"),
            _ => StateSupport::Whole,
        }
    }
    fn compile(
        &self,
        _: &FixedBundleFeedback,
        _: FeedbackCapacity,
    ) -> EpResult<Box<dyn FixedBundleKernel>> {
        match self {
            Self::Bind(s) => Ok(Box::new(Driver(*s))),
            Self::Fail => Err(EpError::KernelFailed("compiler fault".into())),
            _ => panic!("compiled an unaccepted offer"),
        }
    }
}

struct Driver(FeedbackStorage);
struct Snapshot;
impl FeedbackSnapshot for Snapshot {
    fn read(&self, _: &mut [TensorMut]) -> EpResult<()> {
        Err(EpError::KernelFailed("read fault".into()))
    }
}
impl FixedBundleKernel for Driver {
    fn storage(&self) -> FeedbackStorage {
        self.0
    }
    fn seed(&mut self, _: &[TensorView]) -> EpResult<Box<dyn FeedbackSnapshot>> {
        Ok(Box::new(Snapshot))
    }
    fn stage(
        &mut self,
        _: &dyn FeedbackSnapshot,
        _: &[TensorView],
        _: &mut [TensorMut],
    ) -> EpResult<Box<dyn FeedbackSnapshot>> {
        panic!("foreign program reached the kernel")
    }
    fn submit(
        &mut self,
        _: &dyn FeedbackSnapshot,
        _: &[TensorView],
    ) -> EpResult<Box<dyn FeedbackSubmission>> {
        panic!("foreign program reached the kernel")
    }
}

fn select(offers: &[Offer]) -> Result<StateSelection<FixedBundleProgram>> {
    let cpu = CpuExecutionProvider::new().unwrap();
    FixedBundleProgram::select_from(
        &source(),
        offers.iter().map(|o| {
            (
                &cpu as &dyn ExecutionProvider,
                Some(o as &dyn FixedBundleCompiler),
            )
        }),
        LIMIT,
    )
}

#[test]
fn declines_allow_fallback_and_compile_failure_is_terminal() {
    let native = source();
    let cpu = CpuExecutionProvider::new().unwrap();
    let none = FixedBundleProgram::select(&native, &[&cpu], LIMIT).unwrap();
    assert!(none.program.is_none());
    assert!(none.declines[0].reason.contains("no fixed bundle"));
    assert_eq!(native.lower_fixed_feedback().unwrap().links, [(0, 0)]);
    let e = select(&[Offer::Decline, Offer::Fail, Offer::Unreachable])
        .err()
        .unwrap();
    assert!(matches!(
        e,
        SessionError::StateProvider {
            phase: "compile",
            ..
        }
    ));
    assert!(e.to_string().contains("compiler fault"));
}

#[test]
fn lying_or_overflowing_storage_is_rejected_before_dispatch() {
    for storage in [
        FeedbackStorage {
            banks: 3,
            ..STORAGE
        },
        FeedbackStorage {
            lanes: 2,
            ..STORAGE
        },
        FeedbackStorage {
            staging_bytes: 1,
            ..STORAGE
        },
        FeedbackStorage {
            staging_bytes: usize::MAX,
            ..STORAGE
        },
    ] {
        let e = select(&[Offer::Bind(storage), Offer::Unreachable])
            .err()
            .unwrap();
        assert!(e.to_string().contains("buffer limit"), "{e}");
    }
}

#[test]
fn same_provider_and_shape_never_authorize_foreign_versions() {
    let plan = || {
        let s = select(&[Offer::Decline, Offer::Bind(STORAGE), Offer::Unreachable]).unwrap();
        assert_eq!(s.declines[0].reason, "no resident storage");
        s.program.unwrap()
    };
    let base = plan().seed(&[]).unwrap();
    let mut another = plan();
    assert!(
        another
            .stage(&base, &[], &mut [])
            .err()
            .unwrap()
            .to_string()
            .contains("foreign")
    );
    assert!(
        another
            .submit(&base, &[])
            .err()
            .unwrap()
            .to_string()
            .contains("foreign")
    );
    assert!(
        base.read(&mut [])
            .unwrap_err()
            .to_string()
            .contains("read fault")
    );
}
