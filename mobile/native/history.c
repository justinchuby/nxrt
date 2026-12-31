/* Two CPU invocations, one authority. An independent authority must reject
 * even a geometrically identical snapshot. Exercise the generated header. */
#include "nxrt.h"
#include <stdio.h>
#include <string.h>

#define TRY(call) do { \
    status = (call); \
    if (status) { \
        fprintf(stderr, "%s failed: %s\n", #call, nxrt_get_error_message(status)); \
        goto cleanup; \
    } \
} while (0)

#define REJECT(call) do { \
    status = (call); \
    if (!status) { fprintf(stderr, "Unexpected success: %s\n", #call); goto cleanup; } \
    nxrt_release_status(status); status = NULL; \
} while (0)

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    int result = 1;
    NxrtStatus *status = NULL;
    NxrtStateOwner *shared = NULL, *other = NULL;
    NxrtConcurrencyLimiter *host = NULL;
    NxrtInvocation *first = NULL, *second = NULL, *foreign = NULL;
    NxrtState *empty = NULL, *prefix = NULL, *full = NULL, *missing = NULL;
    NxrtResults *outputs = NULL;
    NxrtValue *row = NULL, *zero = NULL, *y = NULL;
    const float x[] = {2, 4}, zeros[] = {0, 0}, expected[] = {1, 2};
    const int64_t dims[] = {1, 1, 1, 2};
    const void *data = NULL;
    size_t size = 0;

    REJECT(nxrt_create_state_owner("pkg.nxrt.state", "KVCache", 0, &shared));
    TRY(nxrt_create_state_owner("pkg.nxrt.state", "KVCache", 2, &shared));
    TRY(nxrt_create_state_owner("pkg.nxrt.state", "KVCache", 2, &other));
    NxrtOwnerInput binding = {"history", shared};
    TRY(nxrt_create_concurrency_limiter(1, &host));
    REJECT(nxrt_create_invocation(argv[1], 1, &binding, 1, host, &first));
    TRY(nxrt_create_invocation(argv[1], 65536, &binding, 1, host, &first));
    TRY(nxrt_create_invocation(argv[1], 65536, &binding, 1, host, &second));
    binding.owner = other;
    TRY(nxrt_create_invocation(argv[1], 65536, &binding, 1, host, &foreign));
    nxrt_release_state_owner(shared);
    shared = NULL;
    TRY(nxrt_empty_state(first, "history", &empty));
    TRY(nxrt_create_tensor(x, sizeof(x), dims, 4, 1, &row));
    TRY(nxrt_create_tensor(zeros, sizeof(zeros), dims, 4, 1, &zero));
    NxrtTensorInput tensor = {"x", row};
    NxrtStateInput state = {"history", empty};
    REJECT(nxrt_invoke(first, NULL, 1, &state, 1, &outputs));
    TRY(nxrt_invoke(first, &tensor, 1, &state, 1, &outputs));
    nxrt_release_invocation(first);
    first = NULL;
    TRY(nxrt_take_state(outputs, "next", &prefix));
    REJECT(nxrt_take_state(outputs, "next", &missing));
    nxrt_release_results(outputs);
    outputs = NULL;

    state.state = prefix;
    tensor.tensor = zero;
    REJECT(nxrt_invoke(foreign, &tensor, 1, &state, 1, &outputs));
    if (outputs) goto cleanup;
    TRY(nxrt_set_concurrency_limit(host, 0));
    REJECT(nxrt_invoke(second, &tensor, 1, &state, 1, &outputs));
    if (outputs) goto cleanup;
    TRY(nxrt_set_concurrency_limit(host, 1));
    TRY(nxrt_invoke(second, &tensor, 1, &state, 1, &outputs));
    TRY(nxrt_take_state(outputs, "next", &full));
    nxrt_release_results(outputs);
    outputs = NULL;
    state.state = full;
    REJECT(nxrt_invoke(second, &tensor, 1, &state, 1, &outputs));
    if (outputs) goto cleanup;
    /* A rejected append and a discarded branch leave the prefix reusable. */
    nxrt_release_state(full);
    full = NULL;
    state.state = prefix;
    TRY(nxrt_invoke(second, &tensor, 1, &state, 1, &outputs));
    TRY(nxrt_take_tensor(outputs, "y", &y));
    nxrt_release_results(outputs);
    outputs = NULL;
    TRY(nxrt_get_tensor_data(y, &data, &size));
    if (size != sizeof(expected) || !data || memcmp(data, expected, size)) {
        fprintf(stderr, "Expected uniform attention over both rows\n");
        goto cleanup;
    }
    puts("Native CPU immutable history, authorized handoff and branch retry passed");
    result = 0;
cleanup:
    nxrt_release_concurrency_limiter(host);
    nxrt_release_status(status);
    nxrt_release_results(outputs);
    nxrt_release_value(y);
    nxrt_release_value(zero);
    nxrt_release_value(row);
    nxrt_release_state(missing);
    nxrt_release_state(full);
    nxrt_release_state(prefix);
    nxrt_release_state(empty);
    nxrt_release_invocation(first);
    nxrt_release_invocation(second);
    nxrt_release_invocation(foreign);
    nxrt_release_state_owner(shared);
    nxrt_release_state_owner(other);
    return result;
}
