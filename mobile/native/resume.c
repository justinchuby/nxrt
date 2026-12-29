/* Run twice against one private directory to exercise process-boundary recovery. */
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
    if (argc != 3) return 2;
    const char *pin = "{\"repository\":\"org/demo\",\"filename\":\"abc.onnx\",\"bytes\":3,"
        "\"revision\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\","
        "\"sha256\":\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"}";
    const char *root = argv[1];
    NxrtHubTransfer *transfer = NULL;
    uint64_t offset = 0;
    char *path = NULL;
    int result = 1;
    TRY(nxrt_hub_transfer_begin(pin, 3, root, &transfer, &offset));
    if (!strcmp(argv[2], "pause")) {
        if (offset != 0) goto cleanup;
        TRY(nxrt_hub_transfer_accept(transfer, 200, NULL));
        TRY(nxrt_hub_transfer_write(transfer, (const uint8_t *)"ab", 2));
    } else {
        if (offset != 2) {
            fprintf(stderr, "Expected a two-byte prefix after restart. Check transfer cache persistence.\n");
            goto cleanup;
        }
        TRY(nxrt_hub_transfer_accept(transfer, 206, "bytes 2-2/3"));
        TRY(nxrt_hub_transfer_write(transfer, (const uint8_t *)"c", 1));
        TRY(nxrt_hub_transfer_finish(transfer, root, &path));
        nxrt_hub_release_string(path);
        path = NULL;
        TRY(nxrt_hub_open(pin, 3, root, &path));
        puts("Native Hub transfer resumed across processes and verified offline");
    }
    result = 0;
cleanup:
    nxrt_hub_release_string(path);
    nxrt_hub_transfer_release(transfer);
    return result;
}
