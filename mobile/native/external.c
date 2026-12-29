/* Stage an ONNX graph before its sidecar, then reopen and execute offline. */
#include "nxrt_hub.h"
#include <stdio.h>
#include <string.h>

#define TRY(call) do { \
    NxrtStatus *status = (call); \
    if (status) { \
        fprintf(stderr, "%s failed: %s\n", #call, nxrt_get_error_message(status)); \
        nxrt_release_status(status); \
        goto cleanup; \
    } \
} while (0)

int main(int argc, char **argv) {
    if (argc != 7 && argc != 3) return 2;
    char *path = NULL, *plan = NULL;
    NxrtSession *session = NULL;
    NxrtDeclarations *source = NULL;
    NxrtSourceInfo info;
    NxrtValue *input = NULL, *output = NULL;
    int result = 1;
    if (argc == 3) {
        // Inspect the graph without opening a corrupt sidecar. Loading must fail.
        TRY(nxrt_inspect_model(argv[2], 4096, &info, &source));
        if (info.external_initializer_tensors != 1) goto cleanup;
        NxrtStatus *corrupt = nxrt_create_session(argv[2], &session);
        if (!corrupt || session) goto cleanup;
        nxrt_release_status(corrupt);
    } else {
        const char *root = argv[1], *listing = argv[2], *graph = argv[3], *weight = argv[4];
        TRY(nxrt_hub_install(graph, 4096, root, argv[5], &path));
        nxrt_hub_release_string(path);
        path = NULL;
        TRY(nxrt_hub_plan_external(graph, root, (const uint8_t *)listing, strlen(listing), 4096, 2, &plan));
        if (!strstr(plan, "weights/w.bin")) goto cleanup;
        NxrtStatus *missing = nxrt_hub_group_path(plan, root, 4096, 2, 1, &path);
        if (!missing || path) goto cleanup;
        nxrt_release_status(missing);
        TRY(nxrt_hub_install(weight, 4096, root, argv[6], &path));
        nxrt_hub_release_string(path);
        TRY(nxrt_hub_group_path(plan, root, 4096, 2, 1, &path));
        nxrt_hub_release_string(path);
        TRY(nxrt_hub_group_path(plan, root, 4096, 2, 0, &path));
    }
    TRY(nxrt_create_session(path ? path : argv[1], &session));
    const int64_t shape[] = {1};
    const float x = 3;
    TRY(nxrt_create_tensor(&x, sizeof(x), shape, 1, 1, &input));
    const NxrtValue *inputs[] = {input};
    const char *names[] = {"X"}, *outputs[] = {"Y"};
    TRY(nxrt_run(session, names, inputs, 1, outputs, 1, &output));
    const void *bytes = NULL;
    size_t length = 0;
    const float expected = 5;
    TRY(nxrt_get_tensor_data(output, &bytes, &length));
    if (length != sizeof(expected) || memcmp(bytes, &expected, length)) goto cleanup;
    puts("Native session added external weight 2 to 3");
    result = 0;
cleanup:
    nxrt_release_declarations(source);
    nxrt_release_value(output);
    nxrt_release_value(input);
    nxrt_release_session(session);
    nxrt_hub_release_string(plan);
    nxrt_hub_release_string(path);
    return result;
}
