/* Build as both ISO C and C++ against the installed-style public header. */
#include "onnx_genai.h"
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

static OgeSampler *make_sampler(Counts *counts) {
    OgeSamplerVTable table = {counts, sample, "lifecycle", release};
    OgeSampler *result = oge_sampler_new(table);
    assert(result);
    return result;
}

#ifdef _WIN32
static unsigned __stdcall drop_unused(void *sampler) {
    oge_sampler_free((OgeSampler *)sampler);
    return 0;
}

static void drop_on_thread(OgeSampler *sampler) {
    HANDLE thread = (HANDLE)_beginthreadex(NULL, 0, drop_unused, sampler, 0, NULL);
    assert(thread != NULL);
    assert(WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0);
    assert(CloseHandle(thread));
}
#else
static void *drop_unused(void *sampler) {
    oge_sampler_free((OgeSampler *)sampler);
    return NULL;
}

static void drop_on_thread(OgeSampler *sampler) {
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

static void check_stream(OgeEngine *engine, Mode mode) {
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
        char *reference = oge_engine_generate(engine, "a", 3);
        assert(reference && strlen(reference) == stream.size && !strcmp(reference, stream.output));
        oge_string_free(reference);
    } else {
        assert(result == OGE_FINISH_CANCELLED);
        assert(stream.count == (mode == BEFORE ? 0u : 1u));
    }
    assert(oge_engine_stream(engine, stream.request, prompt, 1, 3, receive, &stream) == OGE_FINISH_ERROR);
    assert(oge_last_error() && strstr(oge_last_error(), "fresh"));
    oge_generation_cancel(stream.request);
    oge_generation_free(stream.request);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    for (int i = 0; i < 4; i++) {
        Counts unused = {0, 0}, rejected = {0, 0}, accepted = {0, 0};
        drop_on_thread(make_sampler(&unused));
        assert(!unused.calls && unused.drops == 1);
        assert(!oge_engine_load(NULL) && oge_last_error());
        OgeEngine *engine = oge_engine_load(argv[1]);
        if (!engine) {
            fprintf(stderr, "load failed: %s\n", oge_last_error());
            return EXIT_FAILURE;
        }
        assert(!oge_engine_generate_with_sampler(engine, NULL, 2, make_sampler(&rejected)));
        assert(oge_last_error() && !rejected.calls && rejected.drops == 1);
        char *text = oge_engine_generate_with_sampler(engine, "a", 2, make_sampler(&accepted));
        if (!text) {
            /* Native single-session explicitly rejects custom sampling. */
            assert(oge_last_error() && strstr(oge_last_error(), "custom samplers are not supported"));
            assert(!accepted.calls && accepted.drops == 1);
            text = oge_engine_generate(engine, "a", 2);
        } else {
            assert(accepted.calls && accepted.drops == 1);
        }
        if (!text) {
            fprintf(stderr, "generation failed: %s\n", oge_last_error());
            return EXIT_FAILURE;
        }
        check_stream(engine, BEFORE);
        check_stream(engine, DECLINE);
        check_stream(engine, CROSS_THREAD);
        check_stream(engine, COMPLETE);
        oge_engine_free(engine);
        oge_string_free(text);
    }
    return EXIT_SUCCESS;
}
