use std::cell::RefCell;

use super::*;
use crate::DriftNode;

#[derive(Debug, PartialEq)]
enum Event {
    Input(Shape),
    Constant(Shape),
    Reshape(u32, Shape),
    Transpose(u32, Shape),
    Tile(u32, Shape),
    Elementwise(u32, u32, u32),
    InputWords(Shape),
    FullyConnected(u32, u32, Vec<f32>),
    BatchedMatMul(u32, u32),
    NamedShader(Vec<(u32, Vec<u8>)>, Shape),
    Unary(u32, u32),
    Slice(u32, Shape, Shape, Shape, Shape),
    Padding(u32, Shape, Shape, u32, f32),
    Outputs(Vec<(u32, Shape)>),
}

thread_local! { static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) }; }

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn projection_chains_share_builder_values_and_finalize_once() {
    use crate::{BACKEND_PATH, Backend, DeviceGraph};
    use std::{path::PathBuf, sync::Arc};

    let library = PathBuf::from(std::env::var_os(BACKEND_PATH).expect("select the Metal backend"));
    let backend = Arc::new(Backend::load(&library).unwrap());
    let shape = [1, 1, 1, 4];
    let mut builder = Builder::new(&backend.builder_api).unwrap();
    // SAFETY: the activation is an unbound runtime port.
    let activation = unsafe { builder.input(shape, None) }.unwrap();
    let weights = builder.word_input(shape).unwrap();
    let add = r#"
MAIN_FUNCTION($0) {
  if (ucl::GetGlobalId<2>() != 0) return;
  float amount = ucl::Convert<float>(args.weights.Read(0, 0, 0).x);
  args.output.Write(args.x.Read(0, 0, 0) + ucl::Init<float4>(amount), 0, 0, 0);
}
"#;
    let stage = || PackedProjectionStage {
        bank_output: shape,
        gate_output: shape,
        down_output: shape,
        gate_shader: r#"
MAIN_FUNCTION($0) {
  if (ucl::GetGlobalId<2>() != 0) return;
  args.output.Write(args.projected.Read(0, 0, 0) * 2.0f, 0, 0, 0);
}
"#,
        down: (1, add),
        outputs: ProjectionOutputs::Separate,
    };
    let first =
        append_packed_projection_chain(&mut builder, activation, weights, (1, add), stage())
            .unwrap();
    let second =
        append_packed_projection_chain(&mut builder, first[1], weights, (1, add), stage()).unwrap();
    let graph = DeviceGraph {
        handle: builder.finish(&[first[0], second[1]]).unwrap(),
        backend,
    };

    let activation = [1.0_f32, -2.0, 3.0, 0.5];
    let weights = [1_i32, 0, 0, 0];
    let mut projected = [0.0_f32; 4];
    let mut result = [0.0_f32; 4];
    let inputs = [activation.as_ptr().cast(), weights.as_ptr().cast()];
    let outputs = [projected.as_mut_ptr().cast(), result.as_mut_ptr().cast()];
    let mut error = [0; 1024];
    // SAFETY: both input and output arrays match the graph's flat ports
    // and remain live until the synchronous run returns.
    let status = unsafe { graph.handle.run(&inputs, &outputs, &mut error) };
    assert_eq!(
        status,
        0,
        "{}",
        diagnostic("run composed projection chains", &error)
    );
    assert_eq!(projected, [2., -1., 4., 1.5]);
    assert_eq!(result, [13., 1., 21., 11.]);
}

#[derive(Default)]
struct MockBuilder {
    events: Vec<Event>,
    values: Vec<ffi::NxrtDriftTensorDesc>,
}

unsafe extern "C" fn open_device(
    _: u32,
    out: *mut *mut ffi::NxrtDriftDevice,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: the mock device is opaque and never dereferenced by the fixture.
    unsafe { *out = NonNull::<ffi::NxrtDriftDevice>::dangling().as_ptr() };
    0
}

unsafe extern "C" fn release_device(_: *mut ffi::NxrtDriftDevice) {}

unsafe extern "C" fn create(
    _: *mut ffi::NxrtDriftDevice,
    out: *mut Handle,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: the output slot belongs to the live fixture call.
    unsafe { *out = Box::into_raw(Box::<MockBuilder>::default()).cast() };
    0
}

unsafe extern "C" fn release(handle: Handle) {
    // SAFETY: the mock builder owns this allocation until its one release.
    let builder = unsafe { Box::from_raw(handle.cast::<MockBuilder>()) };
    EVENTS.with(|sink| *sink.borrow_mut() = builder.events);
}

unsafe fn get(handle: Handle, value: u32) -> ffi::NxrtDriftTensorDesc {
    // SAFETY: callbacks receive the live mock and only previously emitted IDs.
    unsafe { (&*handle.cast::<MockBuilder>()).values[value as usize] }
}

unsafe fn record(
    handle: Handle,
    out: *mut u32,
    tensor: ffi::NxrtDriftTensorDesc,
    event: Event,
) -> ffi::NxrtDriftStatus {
    // SAFETY: test callbacks receive the unique live mock and writable result.
    let builder = unsafe { &mut *handle.cast::<MockBuilder>() };
    unsafe { *out = builder.values.len() as u32 };
    builder.values.push(tensor);
    builder.events.push(event);
    0
}

unsafe extern "C" fn input(
    h: Handle,
    tensor: *const ffi::NxrtDriftTensorDesc,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: the descriptor is initialized and live through the call.
    let tensor = unsafe { *tensor };
    let event = if tensor.scalar == ffi::NXRT_DRIFT_FFI_I32 {
        Event::InputWords(tensor.bhwc)
    } else {
        Event::Input(tensor.bhwc)
    };
    unsafe { record(h, out, tensor, event) }
}

unsafe extern "C" fn constant(
    h: Handle,
    tensor: *const ffi::NxrtDriftTensorDesc,
    _: *const c_void,
    _: usize,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: the live descriptor and the result slot belong to the caller.
    unsafe { record(h, out, *tensor, Event::Constant((*tensor).bhwc)) }
}

macro_rules! geometry_mock {
    ($name:ident, $variant:ident) => {
        unsafe extern "C" fn $name(
            h: Handle,
            id: u32,
            data: *const i32,
            out: *mut u32,
            _: ffi::NxrtDriftError,
        ) -> ffi::NxrtDriftStatus {
            // SAFETY: the source ID and four-axis descriptor are live.
            let mut tensor = unsafe { get(h, id) };
            tensor.bhwc = unsafe { *data.cast::<Shape>() };
            unsafe { record(h, out, tensor, Event::$variant(id, tensor.bhwc)) }
        }
    };
}
geometry_mock!(reshape, Reshape);
geometry_mock!(tile, Tile);

unsafe extern "C" fn transpose(
    h: Handle,
    id: u32,
    axes: *const u32,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: input ID and axes belong to the live mock invocation.
    let mut tensor = unsafe { get(h, id) };
    let permutation = unsafe { *axes.cast::<[u32; 4]>() }.map(|axis| axis as i32);
    tensor.bhwc = permutation.map(|axis| tensor.bhwc[axis as usize]);
    unsafe { record(h, out, tensor, Event::Transpose(id, permutation)) }
}

unsafe extern "C" fn elementwise(
    h: Handle,
    primitive: u32,
    left: u32,
    right: u32,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: the mock inputs belong to this builder.
    unsafe {
        record(
            h,
            out,
            get(h, left),
            Event::Elementwise(primitive, left, right),
        )
    }
}

unsafe extern "C" fn describe(
    h: Handle,
    id: u32,
    out: *mut ffi::NxrtDriftTensorDesc,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: the live mock owns the value, and out is writable.
    unsafe { *out = get(h, id) };
    0
}

unsafe extern "C" fn compile(
    h: Handle,
    ids: *const u32,
    count: usize,
    out: *mut *mut ffi::NxrtDriftExecutable,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: the mock builder borrows exactly count live value IDs.
    let outputs = unsafe { std::slice::from_raw_parts(ids, count) }
        .iter()
        .map(|&id| (id, unsafe { get(h, id) }.bhwc))
        .collect();
    unsafe {
        (&mut *h.cast::<MockBuilder>())
            .events
            .push(Event::Outputs(outputs))
    };
    unsafe { *out = NonNull::<ffi::NxrtDriftExecutable>::dangling().as_ptr() };
    0
}

unsafe extern "C" fn fully_connected(
    h: Handle,
    id: u32,
    columns: u32,
    context: *mut c_void,
    fill: ffi::NxrtDriftFillWeightsV1,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    let mut tensor = unsafe { get(h, id) };
    let mut weights = vec![0.0; tensor.bhwc[3] as usize * columns as usize];
    let fill = fill.expect("the builder supplies a weight callback");
    // SAFETY: the callback borrows a temporary buffer with the exact weight extent.
    if unsafe { fill(context, weights.as_mut_ptr(), weights.len()) } != 0 {
        return ffi::NXRT_DRIFT_FFI_DEVICE_ERROR as ffi::NxrtDriftStatus;
    }
    tensor.bhwc[3] = columns as i32;
    unsafe { record(h, out, tensor, Event::FullyConnected(id, columns, weights)) }
}

unsafe extern "C" fn batched_matmul(
    h: Handle,
    left: u32,
    right: u32,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    let mut tensor = unsafe { get(h, left) };
    tensor.bhwc[3] = unsafe { get(h, right) }.bhwc[3];
    unsafe { record(h, out, tensor, Event::BatchedMatMul(left, right)) }
}

unsafe extern "C" fn named_shader(
    h: Handle,
    shader: *const ffi::NxrtDriftShaderV1,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: the mock receives initialized descriptors, outputs, and C string names.
    let shader = unsafe { &*shader };
    let named: Vec<_> = unsafe { std::slice::from_raw_parts(shader.inputs, shader.input_count) }
        .iter()
        .map(|input| {
            (
                input.value,
                unsafe { CStr::from_ptr(input.name) }.to_bytes().to_vec(),
            )
        })
        .collect();
    for (i, output) in unsafe { std::slice::from_raw_parts(shader.outputs, shader.output_count) }
        .iter()
        .enumerate()
    {
        unsafe {
            record(
                h,
                out.add(i),
                output.tensor,
                Event::NamedShader(named.clone(), output.tensor.bhwc),
            )
        };
    }
    0
}

unsafe extern "C" fn unary_primitive(
    h: Handle,
    op: u32,
    input: u32,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    unsafe { record(h, out, get(h, input), Event::Unary(op, input)) }
}

unsafe extern "C" fn strided_slice(
    h: Handle,
    input: u32,
    starts: *const i32,
    ends: *const i32,
    steps: *const i32,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: each live descriptor has four initialized axis coordinates.
    let (starts, ends, steps) = unsafe {
        (
            *starts.cast::<Shape>(),
            *ends.cast::<Shape>(),
            *steps.cast::<Shape>(),
        )
    };
    let mut tensor = unsafe { get(h, input) };
    tensor.bhwc =
        std::array::from_fn(|axis| ((ends[axis] - starts[axis]).abs() - 1) / steps[axis].abs() + 1);
    unsafe {
        record(
            h,
            out,
            tensor,
            Event::Slice(input, starts, ends, steps, tensor.bhwc),
        )
    }
}

unsafe extern "C" fn padding(
    h: Handle,
    input: u32,
    before: *const i32,
    after: *const i32,
    reflect: u32,
    out: *mut u32,
    _: ffi::NxrtDriftError,
) -> ffi::NxrtDriftStatus {
    // SAFETY: each live pad descriptor covers four initialized dimensions.
    let (before, after) = unsafe { (*before.cast::<Shape>(), *after.cast::<Shape>()) };
    let mut tensor = unsafe { get(h, input) };
    for axis in 0..4 {
        tensor.bhwc[axis] += before[axis] + after[axis];
    }
    unsafe {
        record(
            h,
            out,
            tensor,
            Event::Padding(input, before, after, reflect, 0.0),
        )
    }
}

thread_local! {
    static RELEASED_EXECUTABLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

unsafe extern "C" fn release_executable(_: *mut ffi::NxrtDriftExecutable) {
    RELEASED_EXECUTABLES.with(|count| count.set(count.get() + 1));
}

#[test]
fn host_executable_releases_once_after_its_builder_and_api_drop() {
    RELEASED_EXECUTABLES.with(|count| count.set(0));
    let graph = {
        let api = mock_api();
        copy_words(&api, 4).unwrap()
    };
    RELEASED_EXECUTABLES.with(|count| assert_eq!(count.get(), 0));
    drop(graph);
    RELEASED_EXECUTABLES.with(|count| assert_eq!(count.get(), 1));
}

#[test]
fn host_dispatch_rejects_missing_ports_before_calling_native() {
    let api = mock_api();
    let graph = copy_words(&api, 4).unwrap();
    let mut detail = [0; 128];
    // SAFETY: there are no buffers and mismatched counts prevent dispatch.
    let status = unsafe { graph.run(&[], &[], &mut detail) };
    assert_eq!(status, ffi::NXRT_DRIFT_FFI_INVALID_ARGUMENT as i32);
    assert!(crate::native_detail(&detail).contains("expects 1 inputs and 1 outputs"));
}

fn mock_api() -> Api {
    // SAFETY: the generated table contains only optional function pointers.
    let mut table: ffi::NxrtDriftApiV5 = unsafe { std::mem::zeroed() };
    table.open_device = Some(open_device);
    table.release_device = Some(release_device);
    table.create_builder = Some(create);
    table.release_builder = Some(release);
    table.input = Some(input);
    table.constant = Some(constant);
    table.reshape = Some(reshape);
    table.transpose = Some(transpose);
    table.tile = Some(tile);
    table.binary = Some(elementwise);
    table.fully_connected = Some(fully_connected);
    table.matmul = Some(batched_matmul);
    table.shader = Some(named_shader);
    table.unary = Some(unary_primitive);
    table.slice = Some(strided_slice);
    table.pad = Some(padding);
    table.value_desc = Some(describe);
    table.compile = Some(compile);
    table.release_executable = Some(release_executable);
    Api {
        primitive: drift::Api::from_test_table(table),
        needs_gles_log: false,
        subgroup: false,
        max_workgroup_bytes: 0,
        max_workgroup_x: 0,
        tensor_ops: false,
        retained_fill: false,
    }
}

fn instruction(op: u32, left: u32, right: u32, output: Shape, geometry: [i32; 8]) -> RegionNode {
    RegionNode {
        node: DriftNode { op, left, right },
        output,
        geometry,
    }
}

#[test]
fn emits_region_primitives_in_rust_and_preserves_export_order() {
    let inputs = [RegionInput::float([1, 1, 1, 6]), RegionInput::float([1; 4])];
    let program = [
        instruction(RESHAPE, 0, 0, [1, 1, 2, 3], [0; 8]),
        instruction(TRANSPOSE, 2, 0, [1, 3, 1, 2], [0, 3, 1, 2, 0, 0, 0, 0]),
        instruction(EXPAND, 3, 0, [2, 3, 1, 2], [0; 8]),
        instruction(crate::SUB_CODE, 4, 1, [2, 3, 1, 2], [0; 8]),
    ];
    let values = [ValuePlan::Live; 6];
    let scalar = 2.0;
    let api = mock_api();
    let commands = Commands::resolve(&inputs, &program, &values).unwrap();
    // SAFETY: the only constant is a live one-element FP32 buffer.
    unsafe {
        commands.compile(
            &api,
            &inputs,
            &[None, Some(NonNull::from(&scalar))],
            &program,
            &values,
            &[5, 3, 5],
        )
    }
    .unwrap();
    EVENTS.with(|events| {
        assert_eq!(
            *events.borrow(),
            [
                Event::Input([1, 1, 1, 6]),
                Event::Constant([1; 4]),
                Event::Reshape(0, [1, 1, 2, 3]),
                Event::Transpose(2, [0, 3, 1, 2]),
                Event::Tile(3, [2, 3, 1, 2]),
                Event::Elementwise(ffi::NXRT_DRIFT_FFI_SUB, 4, 1),
                Event::Outputs(vec![
                    (5, [2, 3, 1, 2]),
                    (3, [1, 3, 1, 2]),
                    (5, [2, 3, 1, 2]),
                ]),
            ]
        )
    });
}

#[test]
fn imports_int64_and_fills_projection_weights_without_uploading_the_source_as_a_tensor() {
    let inputs = [
        RegionInput {
            shape: [1, 1, 1, 2],
            storage: I64_CAST_REGION_INPUT,
        },
        RegionInput::float([1, 1, 2, 3]),
    ];
    let program = [instruction(
        MATMUL,
        0,
        1,
        [1, 1, 1, 3],
        [1, 1, 1, 2, 3, 0, 0, 0],
    )];
    let plan = [
        ValuePlan::Live,
        ValuePlan::Unused,
        ValuePlan::PackedProjection,
    ];
    let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let api = mock_api();
    let commands = Commands::resolve(&inputs, &program, &plan).unwrap();
    // SAFETY: the FP32 initializer covers the six elements of the second input.
    unsafe {
        commands.compile(
            &api,
            &inputs,
            &[None, NonNull::new(data.as_ptr().cast_mut())],
            &program,
            &plan,
            &[2],
        )
    }
    .unwrap();
    EVENTS.with(|events| {
        assert_eq!(
            *events.borrow(),
            [
                Event::InputWords([1, 1, 2, 2]),
                Event::NamedShader(vec![(0, b"source".to_vec())], [1, 1, 2, 1]),
                Event::Reshape(1, [1, 1, 1, 2]),
                Event::FullyConnected(2, 3, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]),
                Event::Outputs(vec![(3, [1, 1, 1, 3])]),
            ]
        )
    });
}

#[test]
fn chooses_small_shader_or_batched_matmul_at_the_existing_boundary() {
    for rows in [4, 5] {
        let left = [1, 2, rows, 3];
        let right = [1, 1, 3, 7];
        let output = [1, 2, rows, 7];
        let inputs = [RegionInput::float(left), RegionInput::float(right)];
        let program = [instruction(
            MATMUL,
            0,
            1,
            output,
            [2, 1, rows, 3, 7, 0, 0, 0],
        )];
        let plan = [ValuePlan::Live; 3];
        let api = mock_api();
        let commands = Commands::resolve(&inputs, &program, &plan).unwrap();
        // SAFETY: no constant pointers are supplied.
        unsafe { commands.compile(&api, &inputs, &[None, None], &program, &plan, &[2]) }.unwrap();
        let matrix_call = if rows == 4 {
            Event::NamedShader(vec![(0, b"left".to_vec()), (1, b"right".to_vec())], output)
        } else {
            Event::BatchedMatMul(0, 1)
        };
        EVENTS.with(|events| {
            assert_eq!(
                *events.borrow(),
                [
                    Event::Input(left),
                    Event::Input(right),
                    matrix_call,
                    Event::Outputs(vec![(2, output)]),
                ]
            )
        });
    }
}

#[test]
fn emits_small_attention_with_named_inputs_in_shader_order() {
    let shapes = [[1, 2, 3, 4], [1, 1, 4, 5], [1, 2, 5, 6], [1, 1, 3, 5]];
    let inputs = shapes.map(RegionInput::float);
    let output = [1, 2, 3, 6];
    let program = [instruction(
        SMALL_ATTENTION,
        0,
        2,
        output,
        [1, 3, 0, 0, 0, 0, 0, 0],
    )];
    let plan = [ValuePlan::Live; 5];
    let api = mock_api();
    let commands = Commands::resolve(&inputs, &program, &plan).unwrap();
    // SAFETY: no constant pointers are supplied.
    unsafe { commands.compile(&api, &inputs, &[None; 4], &program, &plan, &[4]) }.unwrap();
    let mut expected = shapes.into_iter().map(Event::Input).collect::<Vec<_>>();
    expected.push(Event::NamedShader(
        [b"query".as_slice(), b"key", b"value", b"mask"]
            .into_iter()
            .enumerate()
            .map(|(id, name)| (id as u32, name.to_vec()))
            .collect(),
        output,
    ));
    expected.push(Event::Outputs(vec![(4, output)]));
    EVENTS.with(|events| assert_eq!(*events.borrow(), expected));
}

#[test]
fn rust_composes_constant_pad_reverse_slice_and_unary() {
    let inputs = [RegionInput::float([1, 1, 2, 3]), RegionInput::float([1; 4])];
    let constant = 0.0;
    let output = [1, 1, 2, 3];
    let program = [
        instruction(52, 0, 1, [1, 1, 2, 5], [0, 0, 0, 1, 0, 0, 0, 1]),
        instruction(SLICE, 2, 0, output, [0, 0, 0, 4, 1, 1, 1, -2]),
        instruction(6, 3, 0, output, [0; 8]),
    ];
    let plan = [ValuePlan::Live; 5];
    let api = mock_api();
    let commands = Commands::resolve(&inputs, &program, &plan).unwrap();
    // SAFETY: the second input is a live FP32 scalar for the entire call.
    unsafe {
        commands.compile(
            &api,
            &inputs,
            &[None, Some(NonNull::from(&constant))],
            &program,
            &plan,
            &[4],
        )
    }
    .unwrap();
    EVENTS.with(|events| {
        assert_eq!(
            *events.borrow(),
            [
                Event::Input([1, 1, 2, 3]),
                Event::Constant([1; 4]),
                Event::Padding(0, [0, 0, 0, 1], [0, 0, 0, 1], 0, constant),
                Event::Transpose(2, [0, 1, 3, 2]),
                Event::Slice(3, [0, 0, 4, 0], [1, 1, -1, 2], [1, 1, -2, 1], [1, 1, 3, 2]),
                Event::Transpose(4, [0, 1, 3, 2]),
                Event::Unary(2, 5),
                Event::Outputs(vec![(6, output)]),
            ]
        )
    });
}

#[test]
fn nonzero_constant_pad_uses_a_typed_shader() {
    let api = mock_api();
    let mut builder = Builder::new(&api).unwrap();
    let input = builder.float_input([1, 1, 1, 3]).unwrap();
    let output_shape = [1, 1, 1, 5];
    let instruction = instruction(52, 0, 1, output_shape, [0, 0, 0, 1, 0, 0, 0, 1]);
    let output = builder
        .pad(input, layout::PadMode::Constant, &instruction, Some(-0.0))
        .unwrap();
    builder.finish(&[output]).unwrap();
    EVENTS.with(|events| {
        assert_eq!(
            *events.borrow(),
            [
                Event::Input([1, 1, 1, 3]),
                Event::NamedShader(vec![(0, b"src".to_vec())], output_shape),
                Event::Outputs(vec![(1, output_shape)]),
            ]
        );
    });
}

#[test]
fn compile_rejects_a_mismatched_native_port_descriptor() {
    let api = mock_api();
    let mut builder = Builder::new(&api).unwrap();
    let input = builder.word_input([1, 1, 1, 4]).unwrap();
    let incorrect = Value {
        scalar: ffi::NXRT_DRIFT_FFI_F32,
        ..input
    };
    let error = builder.finish(&[incorrect]).unwrap_err();
    assert!(error.to_string().contains("output 0 has shape"));
    EVENTS.with(|events| assert_eq!(*events.borrow(), [Event::InputWords([1, 1, 1, 4])]));
}

#[test]
fn rejects_an_invalid_permutation_and_releases_the_partial_builder() {
    let inputs = [RegionInput::float([1, 1, 2, 3])];
    let program = [instruction(TRANSPOSE, 0, 0, [1, 1, 2, 3], [0; 8])];
    let values = [ValuePlan::Live; 2];
    let api = mock_api();
    let commands = Commands::resolve(&inputs, &program, &values).unwrap();
    // SAFETY: no constant pointers are supplied.
    let error =
        unsafe { commands.compile(&api, &inputs, &[None], &program, &values, &[1]) }.unwrap_err();
    assert!(error.to_string().contains("transpose permutation"));
    EVENTS.with(|events| assert_eq!(*events.borrow(), [Event::Input([1, 1, 2, 3])]));
}
