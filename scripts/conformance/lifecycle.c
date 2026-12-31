/* Build as both ISO C and C++ against the installed-style public header. */
#include "onnx_genai.h"
#include "nxrt_workflow.h"
#include <assert.h>
#ifdef _WIN32
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#endif
#ifdef NDEBUG
#error "Lifecycle checks require assertions"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Counts {
    size_t calls, drops;
} Counts;

static uint32_t sample(void *data, const float *scores, size_t n,
                       const uint32_t *tokens, size_t len, size_t step) {
    Counts *counts = (Counts *)data;
    assert(!counts->drops && scores && n && (!len || tokens));
    assert(step == counts->calls && len == step);
    counts->calls++;
    uint32_t best = 0;
    for (size_t i = 1; i < n; i++)
        if (scores[i] > scores[best]) best = (uint32_t)i;
    return best;
}

static void release(void *data) {
    Counts *counts = (Counts *)data;
    assert(!counts->drops);
    counts->drops++;
}

static NxrtSampler *make_sampler(Counts *counts) {
    NxrtSamplerVTable table = {counts, sample, "lifecycle", release};
    NxrtSampler *result = NULL;
    assert(!nxrt_create_sampler(table, &result));
    assert(result);
    return result;
}

#ifdef _WIN32
static unsigned __stdcall drop_unused(void *sampler) {
    nxrt_release_sampler((NxrtSampler *)sampler);
    return 0;
}

static void drop_on_thread(NxrtSampler *sampler) {
    HANDLE thread = (HANDLE)_beginthreadex(NULL, 0, drop_unused, sampler, 0, NULL);
    assert(thread != NULL);
    assert(WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0);
    assert(CloseHandle(thread));
}
#else
static void *drop_unused(void *sampler) {
    nxrt_release_sampler((NxrtSampler *)sampler);
    return NULL;
}

static void drop_on_thread(NxrtSampler *sampler) {
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, drop_unused, sampler));
    assert(!pthread_join(thread, NULL));
}
#endif

typedef enum { BEFORE, DECLINE, CROSS_THREAD, COMPLETE } Mode;

typedef struct {
    OgeGeneration *request;
    Mode mode;
    size_t count;
    size_t size;
    char output[128];
} Stream;

#ifdef _WIN32
static unsigned __stdcall cancel_request(void *request) {
    oge_generation_cancel((OgeGeneration *)request);
    return 0;
}
#else
static void *cancel_request(void *request) {
    oge_generation_cancel((OgeGeneration *)request);
    return NULL;
}
#endif

static uint8_t receive(void *data, uint32_t token, const uint8_t *bytes, size_t len) {
    Stream *stream = (Stream *)data;
    assert(token < 32 && bytes && len < sizeof(stream->output) - stream->size);
    memcpy(stream->output + stream->size, bytes, len);
    stream->size += len;
    stream->count++;
    if (stream->mode == CROSS_THREAD) {
        /* A blocked consumer must not hold the producer cancellation lock. */
#ifdef _WIN32
        HANDLE thread = (HANDLE)_beginthreadex(NULL, 0, cancel_request, stream->request, 0, NULL);
        assert(thread && WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0);
        assert(CloseHandle(thread));
#else
        pthread_t thread;
        assert(!pthread_create(&thread, NULL, cancel_request, stream->request));
        assert(!pthread_join(thread, NULL));
#endif
    }
    return stream->mode != DECLINE;
}

static void check_stream(OgeEngine *engine, Mode mode, NxrtGeneratedText *reference) {
    Stream stream = {oge_generation_new(engine), mode, 0, 0, {0}};
    assert(stream.request);
    const uint8_t prompt[] = {'a'};
    const uint8_t invalid[] = {0xff};
    assert(oge_engine_stream(engine, stream.request, invalid, 1, 3, receive, &stream) == OGE_FINISH_ERROR);
    assert(oge_last_error() && strstr(oge_last_error(), "UTF-8"));
    assert(oge_engine_stream(engine, stream.request, prompt, 1, 3, NULL, &stream) == OGE_FINISH_ERROR);
    assert(oge_last_error() && stream.count == 0);
    if (mode == BEFORE) oge_generation_cancel(stream.request);
    OgeFinish result = oge_engine_stream(engine, stream.request, prompt, 1, 3, receive, &stream);
    if (result == OGE_FINISH_ERROR) fprintf(stderr, "stream failed: %s\n", oge_last_error());
    assert(!oge_last_error());
    if (mode == COMPLETE) {
        assert(result == OGE_FINISH_MAX_TOKENS && stream.count == 3);
        const uint8_t *bytes = NULL;
        size_t len = 0;
        assert(!nxrt_generated_text_bytes(reference, &bytes, &len));
        assert(len == stream.size && !memcmp(bytes, stream.output, len));
    } else {
        assert(result == OGE_FINISH_CANCELLED);
        assert(stream.count == (mode == BEFORE ? 0u : 1u));
    }
    assert(oge_engine_stream(engine, stream.request, prompt, 1, 3, receive, &stream) == OGE_FINISH_ERROR);
    assert(oge_last_error() && strstr(oge_last_error(), "fresh"));
    oge_generation_cancel(stream.request);
    oge_generation_free(stream.request);
}

static void check_decoder(NxrtModel *model, NxrtGeneratedText *reference, int cancel) {
    const uint8_t prompt[] = {'a'};
    NxrtStreamRun *run = NULL;
    NxrtStreamWait *waiter = NULL;
    assert(!nxrt_start_decoder(model, prompt, 1, 0, 3, 1, 256, &run));
    assert(!nxrt_stream_waiter(run, &waiter));
    const uint8_t *expected = NULL;
    size_t len = 0, offset = 0, count = 0;
    assert(!nxrt_generated_text_bytes(reference, &expected, &len));
    NxrtTextStep *held = NULL;
    for (;;) {
        NxrtTextStep *step = NULL;
        NxrtStepInfo info;
        int32_t status = -1;
        assert(!nxrt_text_next(run, &step, &info, &status));
        if (status == 0) {
            assert(!nxrt_stream_wait(waiter));
            continue;
        }
        if (status != 1) {
            assert(!step);
            if (cancel) {
                assert(status == 3 && count == 1);
            } else {
                assert(status == 2 && info.finish == NXRT_FINISH_MAX_TOKENS);
                assert(count == 3 && offset == len);
            }
            break;
        }
        assert(step && info.operation == 4 && info.token < 32);
        assert(info.text_len <= len - offset);
        assert(!memcmp(info.text, expected + offset, info.text_len));
        offset += info.text_len;
        count++;
        if (cancel) {
            assert(!held);
            held = step;
            assert(!nxrt_stream_cancel(waiter));
        } else {
            nxrt_release_text_step(step);
        }
    }
    nxrt_release_stream_run(run);
    nxrt_release_stream_waiter(waiter);
    nxrt_release_text_step(held);
}

static void check_chat(const char *archive) {
    NxrtModel *model = NULL;
    assert(!nxrt_open_decoder(archive, &model));
    const uint8_t invalid[] = "[]";
    NxrtStreamRun *run = NULL;
    NxrtStatus *error = nxrt_start_decoder(model, invalid, sizeof(invalid) - 1, 1, 4, 1, 64, &run);
    assert(error && !run && nxrt_get_error_message(error));
    nxrt_release_status(error);
    const uint8_t prompt[] = "[{\"role\":\"user\",\"content\":\"hello\"}]";
    assert(!nxrt_start_decoder(model, prompt, sizeof(prompt) - 1, 1, 4, 1, 64, &run));
    NxrtStreamWait *waiter = NULL;
    assert(!nxrt_stream_waiter(run, &waiter));
    size_t count = 0;
    for (;;) {
        NxrtTextStep *step = NULL;
        NxrtStepInfo info;
        int32_t status = -1;
        assert(!nxrt_text_next(run, &step, &info, &status));
        if (status == 0) {
            assert(!nxrt_stream_wait(waiter));
            continue;
        }
        if (status == 2) {
            assert(!step && count == 2 && info.finish == NXRT_FINISH_EOS);
            break;
        }
        assert(status == 1 && step && info.operation == 4 && info.token == 4 + count);
        if (!count) assert(info.text_len == 5 && !memcmp(info.text, "reply", 5));
        count++;
        nxrt_release_text_step(step);
    }
    nxrt_release_stream_waiter(waiter);
    nxrt_release_stream_run(run);
    nxrt_release_workflow_model(model);
}

int main(int argc, char **argv) {
    assert(argc == 3);
    check_chat(argv[2]);
    for (int i = 0; i < 4; i++) {
        Counts unused = {0, 0}, rejected = {0, 0}, accepted = {0, 0};
        drop_on_thread(make_sampler(&unused));
        assert(!unused.calls && unused.drops == 1);
        NxrtModel *model = NULL;
        NxrtGeneratedText *reference = NULL;
        NxrtStatus *error = nxrt_open_decoder(NULL, &model);
        assert(error && !model);
        nxrt_release_status(error);
        error = nxrt_open_decoder(argv[1], &model);
        if (error) {
            fprintf(stderr, "load failed: %s\n", nxrt_get_error_message(error));
            nxrt_release_status(error);
            return EXIT_FAILURE;
        }
        error = nxrt_generate_decoder(model, NULL, 2, make_sampler(&rejected), &reference);
        assert(error && !reference && !rejected.calls && rejected.drops == 1);
        nxrt_release_status(error);
        Counts no_output = {0, 0};
        error = nxrt_generate_decoder(model, "a", 2, make_sampler(&no_output), NULL);
        assert(error && !no_output.calls && no_output.drops == 1);
        nxrt_release_status(error);
        assert(!nxrt_generate_decoder(model, "a", 2, make_sampler(&accepted), &reference));
        assert(accepted.calls == 2 && accepted.drops == 1);
        nxrt_release_generated_text(reference);
        assert(!nxrt_generate_decoder(model, "a", 3, NULL, &reference));
        check_decoder(model, reference, 1);
        check_decoder(model, reference, 0);
        nxrt_release_workflow_model(model);
        /* Compare the mobile callback binding with the independent collected result. */
        assert(!oge_engine_load(NULL) && oge_last_error());
        OgeEngine *engine = oge_engine_load(argv[1]);
        assert(engine);
        check_stream(engine, BEFORE, reference);
        check_stream(engine, DECLINE, reference);
        check_stream(engine, CROSS_THREAD, reference);
        check_stream(engine, COMPLETE, reference);
        oge_engine_free(engine);
        nxrt_release_generated_text(reference);
    }
    return EXIT_SUCCESS;
}
