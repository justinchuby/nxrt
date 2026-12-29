/* Shared host / device CPU smoke for the exact C ABI used by the SDKs. */
#include "nxrt.h"

#include <stdio.h>
#include <string.h>

#define TRY(call) do { \
    status = (call); \
    if (status != NULL) { \
        fprintf(stderr, "%s failed (%d): %s\n", #call, \
                nxrt_get_error_code(status), nxrt_get_error_message(status)); \
        goto cleanup; \
    } \
} while (0)

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s path/to/relu.onnx.textproto\n", argv[0]);
        return 2;
    }
    int result = 1;
    NxrtSession *session = NULL;
    NxrtSessionOptions *options = NULL;
    NxrtValue *input = NULL, *output = NULL;
    NxrtStatus *status = NULL;
    float x[] = {-1, 0, 2, 3};
    const float expected[] = {0, 0, 2, 3};
    const int64_t shape[] = {1, 4};
    const char *inputs[] = {"X"};
    const char *outputs[] = {"Y"};
    const char *invalid[] = {"missing"};
    const int32_t onnx_float = 1;
    int32_t dtype = 0;
    size_t rank = 0, length = 0;
    int64_t dims[2] = {0};
    const void *bytes = NULL;

    NxrtDeclarations *source = NULL;
    NxrtSourceInfo info;
    NxrtDeclaredPort declared;
    status = nxrt_inspect_model(argv[1], 1, &info, &source);
    if (!status || source) goto cleanup;
    nxrt_release_status(status);
    TRY(nxrt_inspect_model(argv[1], 65536, &info, &source));
    if (info.ir_version != 11 || info.default_opset != 29 || info.external_initializer_tensors ||
        info.inputs != 1 || info.outputs != 1) goto cleanup;
    TRY(nxrt_declared_port(source, 0, 0, &declared));
    if (declared.has_initializer || declared.port.rank != 2 || declared.port.data_type != onnx_float ||
        memcmp(declared.dimensions, shape, sizeof(shape))) goto cleanup;
    status = nxrt_declared_port(source, 0, 1, &declared);
    if (nxrt_get_error_code(status) != NXRT_INVALID_ARGUMENT) goto cleanup;
    nxrt_release_status(status);
    nxrt_release_declarations(source);
    source = NULL;

    TRY(nxrt_create_session_options(&options));
    TRY(nxrt_add_session_config_entry(options, "ep.context_enabel", "1"));
    status = nxrt_create_session_with_options(argv[1], options, &session);
    if (nxrt_get_error_code(status) != NXRT_INVALID_ARGUMENT || session != NULL) {
        fprintf(stderr, "Expected invalid option rejection, got %s\n",
                nxrt_get_error_message(status));
        goto cleanup;
    }
    nxrt_release_status(status);

    TRY(nxrt_create_session(argv[1], &session));
    NxrtSessionPlacement plan;
    NxrtExecutionRegion region;
    TRY(nxrt_session_placement(session, &plan));
    TRY(nxrt_session_region(session, 0, &region));
    if (!region.provider_len || region.device_len != 3 || memcmp(region.device, "cpu", 3) ||
        region.device_index != 0 || region.source_nodes != (plan.regions < 0 ? -1 : 1)) goto cleanup;
    status = nxrt_session_region(session, 1, &region);
    if (nxrt_get_error_code(status) != NXRT_INVALID_ARGUMENT) goto cleanup;
    nxrt_release_status(status);
    status = NULL;
    NxrtSessionDiagnostics stats;
    status = nxrt_session_diagnostics(session, &stats);
    if (nxrt_get_error_code(status) != NXRT_INVALID_ARGUMENT) goto cleanup;
    nxrt_release_status(status);
    status = nxrt_enable_activation_memory_plan(session);
    if (nxrt_get_error_code(status) != NXRT_INVALID_ARGUMENT) goto cleanup;
    nxrt_release_status(status);
    nxrt_release_session(session);
    session = NULL;
    nxrt_release_session_options(options);
    options = NULL;
    TRY(nxrt_create_session_options(&options));
    TRY(nxrt_enable_session_diagnostics(options));
    TRY(nxrt_limit_model_load_bytes(options, 65536));
    TRY(nxrt_create_session_with_options(argv[1], options, &session));
    TRY(nxrt_session_diagnostics(session, &stats));
    TRY(nxrt_enable_activation_memory_plan(session));
    if (stats.planned_activation_bytes != -1 || stats.runs != 0 || stats.last_run_ns != -1 || stats.load_ns < 0 ||
        stats.device_len != 3 || memcmp(stats.device, "cpu", 3)) goto cleanup;
    NxrtPort port;
    size_t count;
    for (int side = 0; side <= 1; side++) {
        TRY(nxrt_session_port_count(session, side, &count));
        if (count != 1) goto cleanup;
        TRY(nxrt_session_port(session, side, 0, &port, NULL, 0));
        if (port.name_len != 1 || port.name[0] != (side ? 'Y' : 'X') ||
            port.data_type != onnx_float || port.rank != 2) goto cleanup;
        status = nxrt_session_port(session, side, 0, &port, dims, 1);
        if (nxrt_get_error_code(status) != NXRT_INVALID_ARGUMENT) goto cleanup;
        nxrt_release_status(status);
        TRY(nxrt_session_port(session, side, 0, &port, dims, 2));
        if (memcmp(shape, dims, sizeof(shape)) != 0) goto cleanup;
    }
    TRY(nxrt_create_tensor(x, sizeof(x), shape, 2, onnx_float, &input));
    const NxrtValue *values[] = {input};
    memset(x, 0, sizeof(x)); /* Inputs must outlive the source buffer. */

    status = nxrt_run(session, inputs, values, 1, invalid, 1, &output);
    if (nxrt_get_error_code(status) != NXRT_INVALID_ARGUMENT ||
        !strstr(nxrt_get_error_message(status), "missing") || output != NULL) {
        fprintf(stderr, "Expected an actionable missing output error, got %s\n",
                nxrt_get_error_message(status));
        goto cleanup;
    }
    nxrt_release_status(status);
    TRY(nxrt_run(session, inputs, values, 1, outputs, 1, &output));
    TRY(nxrt_session_diagnostics(session, &stats));
    if (stats.planned_activation_bytes < 0 || stats.runs != 1 || stats.last_run_ns < 0 || stats.total_run_ns != stats.last_run_ns)
        goto cleanup;
    nxrt_release_session(session);
    session = NULL;
    nxrt_release_value(input);
    input = NULL;

    TRY(nxrt_get_tensor_dtype(output, &dtype));
    TRY(nxrt_get_tensor_rank(output, &rank));
    TRY(nxrt_get_tensor_shape(output, dims, 2));
    TRY(nxrt_get_tensor_data(output, &bytes, &length));
    if (dtype != onnx_float || rank != 2 || dims[0] != 1 || dims[1] != 4 ||
        length != sizeof(expected) || !bytes || memcmp(bytes, expected, length)) {
        fprintf(stderr, "Expected Y = FLOAT[1,4] {0, 0, 2, 3} for %s\n", argv[1]);
        goto cleanup;
    }
    printf("NXRT %s Native CPU ReLU passed\n", nxrt_get_version_string());
    result = 0;

cleanup:
    nxrt_release_declarations(source);
    nxrt_release_status(status);
    nxrt_release_value(output);
    nxrt_release_value(input);
    nxrt_release_session(session);
    nxrt_release_session_options(options);
    return result;
}
