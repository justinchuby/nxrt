/* Build as both ISO C and C++ against the installed-style public header. */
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

#ifdef _WIN32
static unsigned __stdcall cancel_request(void *request) {
    assert(!nxrt_stream_cancel((NxrtStreamWait *)request));
    return 0;
}
#else
static void *cancel_request(void *request) {
    assert(!nxrt_stream_cancel((NxrtStreamWait *)request));
    return NULL;
}
#endif

static void cancel_on_thread(NxrtStreamWait *waiter) {
#ifdef _WIN32
    HANDLE thread = (HANDLE)_beginthreadex(NULL, 0, cancel_request, waiter, 0, NULL);
    assert(thread && WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0);
    assert(CloseHandle(thread));
#else
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, cancel_request, waiter));
    assert(!pthread_join(thread, NULL));
#endif
}

static void check_invalid_decoder(NxrtModel *model) {
    const uint8_t invalid[] = {0xff};
    const uint8_t messages[] = "[{\"role\":\"user\",\"content\":\"hello\"}]";
    NxrtStreamRun *run = NULL;
    NxrtStatus *error = nxrt_start_decoder(model, invalid, 1, 0, 3, 1, 256, &run);
    assert(error && !run && strstr(nxrt_get_error_message(error), "UTF-8"));
    nxrt_release_status(error);
    error = nxrt_start_decoder(model, messages, sizeof(messages) - 1, 1, 3, 1, 256, &run);
    assert(error && !run && strstr(nxrt_get_error_message(error), "package.prompt_template"));
    nxrt_release_status(error);
    error = nxrt_start_decoder(model, messages, sizeof(messages) - 1, 0, 3, 1, 256, NULL);
    assert(error);
    nxrt_release_status(error);
}

typedef enum { COMPLETE, CANCEL_HELD, CANCEL_BEFORE_READ } Mode;

static void check_decoder(NxrtModel *model, NxrtGeneratedText *reference, Mode mode) {
    const uint8_t prompt[] = {'a'};
    NxrtStreamRun *run = NULL;
    NxrtStreamWait *waiter = NULL;
    assert(!nxrt_start_decoder(model, prompt, 1, 0, 3, 1, 256, &run));
    assert(!nxrt_stream_waiter(run, &waiter));
    if (mode == CANCEL_BEFORE_READ) assert(!nxrt_stream_cancel(waiter));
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
            if (mode == CANCEL_BEFORE_READ) {
                /* A publication may have won the race before cancellation. */
                assert(status == 3 && count <= 1);
            } else if (mode == CANCEL_HELD) {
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
        if (mode == CANCEL_HELD) {
            assert(!held);
            held = step;
            cancel_on_thread(waiter);
        } else {
            nxrt_release_text_step(step);
        }
    }
    assert(!nxrt_stream_cancel(waiter));
    NxrtTextStep *end = NULL;
    NxrtStepInfo last;
    int32_t status = -1;
    assert(!nxrt_text_next(run, &end, &last, &status));
    assert(!end && status == 4);
    nxrt_release_stream_run(run);
    nxrt_release_stream_waiter(waiter);
    nxrt_release_text_step(held);
}

static void check_chat(const char *archive) {
    NxrtModel *model = NULL;
    NxrtStatus *load = nxrt_open_decoder(archive, &model);
    if (load) fprintf(stderr, "open decoder: %s\n", nxrt_get_error_message(load));
    assert(!load);
    Counts counts = {0, 0};
    NxrtGeneratedText *generated = NULL;
    NxrtStatus *failure = nxrt_generate_decoder(model, "user hello assistant", 5,
                                                make_sampler(&counts), &generated);
    assert(failure && !generated && !counts.calls && counts.drops == 1);
    nxrt_release_status(failure);
    Counts valid = {0, 0};
    failure = nxrt_generate_decoder(model, "user hello assistant", 4,
                                    make_sampler(&valid), &generated);
    if (failure) fprintf(stderr, "generate: %s\n", nxrt_get_error_message(failure));
    assert(!failure && generated && valid.calls == 2 && valid.drops == 1);
    const uint8_t *text = NULL;
    size_t size = 0;
    assert(!nxrt_generated_text_bytes(generated, &text, &size));
    assert(size == 5 && !memcmp(text, "reply", size));
    nxrt_release_generated_text(generated);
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

static void check_tokens(const char *path) {
    NxrtModel *model = NULL;
    assert(!nxrt_inspect_workflow_model(path, NULL, NULL, 0, &model));
    assert(!nxrt_prepare_tensor_model(model, NULL, "nxrt.tensor", 1));
    const uint8_t prompt[] = {'a'};
    const char *keys[] = {NULL, "", "missing", "reply"};
    NxrtStreamRun *run = NULL;
    for (size_t i = 0; i < 4; ++i) {
        NxrtStatus *error = nxrt_start_tokens(model, keys[i], NULL, prompt, 1,
            NULL, 0, i == 3 ? 3 : 0, 1, 1, 1, 256, &run);
        assert(error && !run);
        nxrt_release_status(error);
    }
    /* A validated empty run needs no token credit beyond a positive byte bound. */
    assert(!nxrt_start_tokens(model, "reply", NULL, prompt, 1, NULL, 0, 2, 1, 0, 1, 1, &run));
    NxrtStreamWait *empty_waiter = NULL;
    assert(!nxrt_stream_waiter(run, &empty_waiter));
    NxrtTextStep *empty_step = NULL;
    NxrtStepInfo empty_info;
    int32_t empty_status = -1;
    for (;;) {
        assert(!nxrt_text_next(run, &empty_step, &empty_info, &empty_status));
        if (empty_status != 0) break;
        assert(!nxrt_stream_wait(empty_waiter));
    }
    assert(!empty_step && empty_status == 2);
    assert(!nxrt_text_next(run, &empty_step, &empty_info, &empty_status));
    assert(!empty_step && empty_status == 4);
    nxrt_release_stream_waiter(empty_waiter);
    nxrt_release_stream_run(run);
    run = NULL;
    for (int render = 0; render <= 2; ++render) {
        assert(!nxrt_start_tokens(model, "reply", NULL, prompt, 1, NULL, 0,
                                  render, 1, 1, 1, 256, &run));
        NxrtStreamWait *waiter = NULL;
        assert(!nxrt_stream_waiter(run, &waiter));
        int count = 0;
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
                assert(!step && count == 1);
                break;
            }
            count++;
            assert(status == 1 && step && count == 1);
            assert(info.operation == 3 && info.rows == 1 && info.token == 1);
            assert(!info.stopped && !info.feedback_bytes && info.changed == (render != 0));
            const char *expected = render == 2 ? "a k" : render == 1 ? "k" : "";
            assert(info.text_len == strlen(expected));
            if (info.text_len) assert(!memcmp(info.text, expected, info.text_len));
            nxrt_release_text_step(step);
        }
        nxrt_release_stream_waiter(waiter);
        nxrt_release_stream_run(run);
        run = NULL;
    }
    nxrt_release_workflow_model(model);
}

int main(int argc, char **argv) {
    assert(argc == 4);
    check_tokens(argv[3]);
    check_chat(argv[2]);
    for (int i = 0; i < 4; i++) {
        Counts unused = {0, 0}, rejected = {0, 0}, accepted = {0, 0};
        drop_on_thread(make_sampler(&unused));
        assert(!unused.calls && unused.drops == 1);
        NxrtModel *model = NULL;
        NxrtGeneratedText *reference = NULL;
        NxrtStatus *error = nxrt_open_decoder(NULL, &model);
        assert(error && !model && nxrt_get_error_message(error));
        nxrt_release_workflow_model(NULL);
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
        check_invalid_decoder(model);
        check_decoder(model, reference, CANCEL_BEFORE_READ);
        check_decoder(model, reference, CANCEL_HELD);
        check_decoder(model, reference, COMPLETE);
        nxrt_release_workflow_model(model);
        const uint8_t *retained = NULL;
        size_t size = 0;
        assert(!nxrt_generated_text_bytes(reference, &retained, &size));
        assert(retained && size);
        nxrt_release_generated_text(reference);
    }
    return EXIT_SUCCESS;
}
