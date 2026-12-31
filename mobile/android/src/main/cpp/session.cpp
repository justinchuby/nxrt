#include <jni.h>
#include <nxrt.h>

#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// Preserve VM failures (including OOM) while unwinding all owned NXRT values.
struct PendingException {};

template <typename T> T required(T ref) {
    if (!ref) throw PendingException{};
    return ref;
}

void checked(JNIEnv *env) {
    if (env->ExceptionCheck()) throw PendingException{};
}

// Local frames bound JNI references even for graphs with hundreds of ports.
struct Frame {
    JNIEnv *env;
    explicit Frame(JNIEnv *env) : env(env) {
        if (env->PushLocalFrame(8) < 0) throw PendingException{};
    }
    ~Frame() { env->PopLocalFrame(nullptr); }
};

jsize arraySize(size_t count) {
    if (count > static_cast<size_t>(std::numeric_limits<jsize>::max()))
        throw std::length_error("NXRT tensor exceeds JVM array limits. Use a smaller input or output.");
    return static_cast<jsize>(count);
}

jbyteArray bytes(JNIEnv *env, const void *src, size_t len) {
    const jsize count = arraySize(len);
    auto result = required(env->NewByteArray(count));
    if (count) env->SetByteArrayRegion(result, 0, count, static_cast<const jbyte *>(src));
    checked(env);
    return result;
}

void check(JNIEnv *env, NxrtStatus *error) {
    if (!error) return;
    std::unique_ptr<NxrtStatus, decltype(&nxrt_release_status)> status(error, nxrt_release_status);
    auto type = required(env->FindClass("ai/nxrt/NxrtException"));
    auto ctor = required(env->GetMethodID(type, "<init>", "(I[B)V"));
    auto message = nxrt_get_error_message(error);
    auto detail = bytes(env, message, std::strlen(message));
    auto exc = required(env->NewObject(type, ctor, static_cast<jint>(nxrt_get_error_code(error)), detail));
    env->Throw(static_cast<jthrowable>(exc));
    throw PendingException{};
}

template <typename T, typename Fn> T guarded(JNIEnv *env, Fn fn) noexcept {
    try {
        return fn();
    } catch (PendingException &) {
        if (!env->ExceptionCheck())
            env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "Missing JNI argument");
    } catch (const std::bad_alloc &) {
        env->ThrowNew(env->FindClass("java/lang/OutOfMemoryError"), "NXRT could not allocate tensor buffers");
    } catch (const std::length_error &e) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), e.what());
    } catch (...) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "Unexpected NXRT JNI failure");
    }
    return T{};
}

// Kotlin supplies standard UTF-8. JNI modified UTF-8 corrupts supplementary characters.
std::string utf8(JNIEnv *env, jbyteArray array) {
    const auto n = env->GetArrayLength(required(array));
    std::string text(n, '\0');
    if (n) env->GetByteArrayRegion(array, 0, n, reinterpret_cast<jbyte *>(text.data()));
    checked(env);
    return text;
}

struct Names {
    std::vector<std::string> storage;
    std::vector<const char *> pointers;
    Names(JNIEnv *env, jobjectArray names) {
        const jsize count = env->GetArrayLength(names);
        storage.reserve(count);
        pointers.reserve(count);
        for (jsize i = 0; i < count; ++i) {
            Frame frame(env);
            auto data = static_cast<jbyteArray>(env->GetObjectArrayElement(names, i));
            storage.push_back(utf8(env, data));
            pointers.push_back(storage.back().c_str());
        }
    }
};

struct Outputs {
    std::vector<NxrtValue *> values;
    explicit Outputs(size_t count) : values(count, nullptr) {}
    ~Outputs() {
        for (auto *value : values) nxrt_release_value(value);
    }
};

using TensorHandle = std::unique_ptr<NxrtValue, decltype(&nxrt_release_value)>;

std::vector<TensorHandle> readTensors(JNIEnv *env, size_t expected, jobjectArray tensors) {
    const jsize count = env->GetArrayLength(tensors);
    if (static_cast<size_t>(count) != expected)
        throw std::length_error("Provide one tensor for each NXRT input name");

    auto type = required(env->FindClass("ai/nxrt/Tensor"));
    auto dtype = required(env->GetFieldID(type, "dtype", "I"));
    auto shape = required(env->GetFieldID(type, "shape", "[J"));
    auto data = required(env->GetFieldID(type, "data", "[B"));

    std::vector<TensorHandle> owned;
    owned.reserve(count);
    for (jsize i = 0; i < count; ++i) {
        Frame frame(env);
        auto tensor = required(env->GetObjectArrayElement(tensors, i));
        auto dims = required(static_cast<jlongArray>(env->GetObjectField(tensor, shape)));
        auto raw = required(static_cast<jbyteArray>(env->GetObjectField(tensor, data)));
        auto code = env->GetIntField(tensor, dtype);
        const auto rank = env->GetArrayLength(dims);
        std::vector<jlong> jshape(rank);
        if (rank) env->GetLongArrayRegion(dims, 0, rank, jshape.data());
        checked(env);
        std::vector<int64_t> sizes(jshape.begin(), jshape.end());
        NxrtValue *value = nullptr;
        const auto n = env->GetArrayLength(raw);
        auto buffer = n ? required(env->GetByteArrayElements(raw, nullptr)) : nullptr;
        auto status = nxrt_create_tensor(buffer, n, sizes.data(), sizes.size(), code, &value);
        if (buffer) env->ReleaseByteArrayElements(raw, buffer, JNI_ABORT);
        check(env, status);
        owned.emplace_back(value, nxrt_release_value);
    }

    return owned;
}

std::vector<TensorHandle> readTensors(JNIEnv *env, const Names &input, jobjectArray tensors) {
    return readTensors(env, input.pointers.size(), tensors);
}

jobjectArray copyOutputs(JNIEnv *env, const Outputs &result) {
    auto type = required(env->FindClass("ai/nxrt/Tensor"));
    auto ctor = required(env->GetMethodID(type, "<init>", "(I[J[B)V"));
    const auto outCount = arraySize(result.values.size());
    auto array = required(env->NewObjectArray(outCount, type, nullptr));
    for (jsize i = 0; i < outCount; ++i) {
        Frame frame(env);
        const NxrtValue *value = result.values[i];
        int32_t code;
        size_t rank, size;
        const void *buffer;
        check(env, nxrt_get_tensor_dtype(value, &code));
        check(env, nxrt_get_tensor_rank(value, &rank));
        const auto dimCount = arraySize(rank);
        std::vector<int64_t> dims(rank);
        check(env, nxrt_get_tensor_shape(value, dims.data(), rank));
        check(env, nxrt_get_tensor_data(value, &buffer, &size));
        auto jsizes = required(env->NewLongArray(dimCount));
        std::vector<jlong> sizes(dims.begin(), dims.end());
        if (dimCount) env->SetLongArrayRegion(jsizes, 0, dimCount, sizes.data());
        checked(env);
        auto tensor = required(env->NewObject(type, ctor, static_cast<jint>(code), jsizes,
                                               bytes(env, buffer, size)));
        env->SetObjectArrayElement(array, i, tensor);
        checked(env);
    }
    return array;
}

template <typename Handle, typename Run>
jobjectArray run(JNIEnv *env, Handle *session, jobjectArray names, jobjectArray tensors,
                 jobjectArray outputs, Run invoke) {
    const Names input(env, names), output(env, outputs);
    auto owned = readTensors(env, input, tensors);
    std::vector<const NxrtValue *> inputs;
    for (auto &value : owned) inputs.push_back(value.get());
    Outputs result(output.pointers.size());
    check(env, invoke(session, input.pointers.data(), inputs.data(), inputs.size(),
                        output.pointers.data(), result.values.size(), result.values.data()));

    return copyOutputs(env, result);
}

template <typename Binding, typename Handle>
std::vector<Binding> namedHandles(JNIEnv *env, const Names &names, jlongArray handles) {
    const auto n = env->GetArrayLength(required(handles));
    if (static_cast<size_t>(n) != names.pointers.size())
        throw std::length_error("Provide one state handle per name");
    std::vector<jlong> raw(n);
    if (n) env->GetLongArrayRegion(handles, 0, n, raw.data());
    checked(env);
    std::vector<Binding> bindings;
    for (jsize i = 0; i < n; ++i)
        bindings.push_back({names.pointers[i], reinterpret_cast<const Handle *>(raw[i])});
    return bindings;
}

struct TensorBindings {
    Names names;
    std::vector<TensorHandle> owned;
    std::vector<NxrtTensorInput> feeds;
    TensorBindings(JNIEnv *env, jobjectArray keys, jobjectArray values)
        : names(env, keys), owned(readTensors(env, names, values)) {
        for (size_t i = 0; i < owned.size(); ++i)
            feeds.push_back({names.pointers[i], owned[i].get()});
    }
};
} // namespace

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_ConcurrencyLimiterNative_create(JNIEnv *env, jobject, jint limit) {
    return guarded<jlong>(env, [&] {
        NxrtConcurrencyLimiter *host = nullptr;
        check(env, nxrt_create_concurrency_limiter(limit, &host));
        return reinterpret_cast<jlong>(host);
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_ConcurrencyLimiterNative_update(JNIEnv *env, jobject, jlong handle, jint limit) {
    guarded<int>(env, [&] {
        check(env, nxrt_set_concurrency_limit(reinterpret_cast<NxrtConcurrencyLimiter *>(handle), limit));
        return 0;
    });
}

extern "C" JNIEXPORT jintArray JNICALL Java_ai_nxrt_ConcurrencyLimiterNative_snapshot(JNIEnv *env, jobject, jlong handle) {
    return guarded<jintArray>(env, [&] {
        uint32_t limit = 0, active = 0;
        check(env, nxrt_concurrency_snapshot(reinterpret_cast<NxrtConcurrencyLimiter *>(handle), &limit, &active));
        const jint counts[] = {static_cast<jint>(limit), static_cast<jint>(active)};
        auto out = required(env->NewIntArray(2));
        env->SetIntArrayRegion(out, 0, 2, counts);
        checked(env);
        return out;
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_ConcurrencyLimiterNative_release(JNIEnv *, jobject, jlong handle) {
    nxrt_release_concurrency_limiter(reinterpret_cast<NxrtConcurrencyLimiter *>(handle));
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_Native_open(JNIEnv *env, jobject, jbyteArray path, jboolean diagnostics, jlong limit,
                                                               jbyteArray device, jboolean fallback, jlong host) {
    return guarded<jlong>(env, [&] {
        NxrtSession *session = nullptr;
        auto model = utf8(env, path);
        if (diagnostics || limit || device || host) {
            NxrtSessionOptions *raw = nullptr;
            check(env, nxrt_create_session_options(&raw));
            std::unique_ptr<NxrtSessionOptions, decltype(&nxrt_release_session_options)>
                options(raw, nxrt_release_session_options);
            if (host) check(env, nxrt_set_session_concurrency_limiter(raw, reinterpret_cast<NxrtConcurrencyLimiter *>(host)));
            if (device) check(env, nxrt_set_session_device(raw, utf8(env, device).c_str(), fallback));
            if (diagnostics) check(env, nxrt_enable_session_diagnostics(raw));
            if (limit) check(env, nxrt_limit_model_load_bytes(raw, static_cast<size_t>(limit)));
            check(env, nxrt_create_session_with_options(model.c_str(), raw, &session));
        } else {
            check(env, nxrt_create_session(model.c_str(), &session));
        }
        return reinterpret_cast<jlong>(session);
    });
}

extern "C" JNIEXPORT jobjectArray JNICALL Java_ai_nxrt_Native_run(
    JNIEnv *env, jobject, jlong ptr, jobjectArray names, jobjectArray tensors, jobjectArray outputs) {
    return guarded<jobjectArray>(env, [&] {
        return run(env, reinterpret_cast<NxrtSession *>(ptr), names, tensors, outputs, nxrt_run);
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_Native_close(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_session(reinterpret_cast<NxrtSession *>(ptr));
}

#ifdef NXRT_HUB
#include <nxrt_hub.h>

namespace {
template <typename Fn> jbyteArray hubResult(JNIEnv *env, Fn operation) {
    return guarded<jbyteArray>(env, [&] {
        char *out = nullptr;
        check(env, operation(&out));
        std::unique_ptr<char, decltype(&nxrt_hub_release_string)> owned(out, nxrt_hub_release_string);
        return bytes(env, required(out), std::strlen(out));
    });
}
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_planExternal(JNIEnv *env, jobject, jbyteArray graph, jbyteArray root,
                                    jbyteArray listing, jlong limit, jint count) {
    return hubResult(env, [&](char **out) {
        auto body = utf8(env, listing);
        return nxrt_hub_plan_external(utf8(env, graph).c_str(), utf8(env, root).c_str(),
                                      reinterpret_cast<const uint8_t *>(body.data()), body.size(), limit, count, out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_groupPath(JNIEnv *env, jobject, jbyteArray plan, jbyteArray root,
                                 jlong limit, jint count, jboolean publish) {
    return hubResult(env, [&](char **out) {
        return nxrt_hub_group_path(utf8(env, plan).c_str(), utf8(env, root).c_str(), limit, count, publish, out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_parseLink(JNIEnv *env, jobject, jbyteArray link) {
    return hubResult(env, [&](char **out) {
        return nxrt_hub_parse_link(utf8(env, link).c_str(), out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_searchUrl(JNIEnv *env, jobject, jbyteArray query) {
    return hubResult(env, [&](char **out) {
        return nxrt_hub_search_url(utf8(env, query).c_str(), out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_searchResults(JNIEnv *env, jobject, jbyteArray data) {
    return hubResult(env, [&](char **out) {
        auto body = utf8(env, data);
        return nxrt_hub_search_results(reinterpret_cast<const uint8_t *>(body.data()), body.size(), out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_browse(JNIEnv *env, jobject, jbyteArray repo, jbyteArray rev, jbyteArray listing, jint count) {
    return hubResult(env, [&](char **out) {
        auto body = utf8(env, listing);
        return nxrt_hub_browse(utf8(env, repo).c_str(), utf8(env, rev).c_str(),
                               reinterpret_cast<const uint8_t *>(body.data()), body.size(), count, out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_metadata(JNIEnv *env, jobject, jbyteArray repo, jbyteArray rev) {
    return hubResult(env, [&](char **out) {
        return nxrt_hub_metadata_url(utf8(env, repo).c_str(), utf8(env, rev).c_str(), out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_resolve(JNIEnv *env, jobject, jbyteArray repo, jbyteArray rev, jbyteArray file,
                               jbyteArray listing, jlong limit, jint count) {
    return hubResult(env, [&](char **out) {
        auto body = utf8(env, listing);
        return nxrt_hub_review(utf8(env, repo).c_str(), utf8(env, rev).c_str(), utf8(env, file).c_str(),
                                reinterpret_cast<const uint8_t *>(body.data()), body.size(), limit, count, out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_inspect(JNIEnv *env, jobject, jbyteArray json, jlong limit, jlong available) {
    return hubResult(env, [&](char **out) {
        const uint64_t budget = static_cast<uint64_t>(available);
        return nxrt_hub_inspect_install(utf8(env, json).c_str(), limit, available < 0 ? nullptr : &budget, out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_url(JNIEnv *env, jobject, jbyteArray json, jlong limit) {
    return hubResult(env, [&](char **out) {
        return nxrt_hub_file_url(utf8(env, json).c_str(), limit, out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_basename(JNIEnv *env, jobject, jbyteArray json, jlong limit) {
    return hubResult(env, [&](char **out) {
        return nxrt_hub_basename(utf8(env, json).c_str(), limit, out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_open(JNIEnv *env, jobject, jbyteArray json, jlong limit, jbyteArray root) {
    return hubResult(env, [&](char **out) {
        return nxrt_hub_open(utf8(env, json).c_str(), limit, utf8(env, root).c_str(), out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_HubNative_install(JNIEnv *env, jobject, jbyteArray json, jlong limit,
                               jbyteArray root, jbyteArray transfer) {
    return hubResult(env, [&](char **out) {
        return nxrt_hub_install(utf8(env, json).c_str(), limit, utf8(env, root).c_str(),
                                utf8(env, transfer).c_str(), out);
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_HubNative_begin(
    JNIEnv *env, jobject, jbyteArray json, jlong limit, jbyteArray cache, jlongArray position) {
    return guarded<jlong>(env, [&] {
        NxrtHubTransfer *transfer = nullptr;
        uint64_t offset = 0;
        check(env, nxrt_hub_transfer_begin(utf8(env, json).c_str(), limit, utf8(env, cache).c_str(),
                                          &transfer, &offset));
        std::unique_ptr<NxrtHubTransfer, decltype(&nxrt_hub_transfer_release)>
            owned(transfer, nxrt_hub_transfer_release);
        const jlong value = static_cast<jlong>(offset);
        env->SetLongArrayRegion(required(position), 0, 1, &value);
        checked(env);
        return reinterpret_cast<jlong>(owned.release());
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_HubNative_accept(
    JNIEnv *env, jobject, jlong handle, jint status, jbyteArray range) {
    guarded<int>(env, [&] {
        check(env, nxrt_hub_transfer_accept(reinterpret_cast<NxrtHubTransfer *>(handle), status,
                                           range ? utf8(env, range).c_str() : nullptr));
        return 0;
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_HubNative_write(
    JNIEnv *env, jobject, jlong handle, jbyteArray data, jint count) {
    guarded<int>(env, [&] {
        if (count <= 0 || count > env->GetArrayLength(required(data)))
            throw std::length_error("Invalid Hub chunk length. Pass a nonempty buffer.");
        std::vector<uint8_t> chunk(count);
        env->GetByteArrayRegion(data, 0, count, reinterpret_cast<jbyte *>(chunk.data()));
        checked(env);
        check(env, nxrt_hub_transfer_write(reinterpret_cast<NxrtHubTransfer *>(handle), chunk.data(), chunk.size()));
        return 0;
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL Java_ai_nxrt_HubNative_finish(
    JNIEnv *env, jobject, jlong handle, jbyteArray root) {
    return hubResult(env, [&](char **out) {
        return nxrt_hub_transfer_finish(reinterpret_cast<NxrtHubTransfer *>(handle), utf8(env, root).c_str(), out);
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_HubNative_release(JNIEnv *, jobject, jlong handle) {
    nxrt_hub_transfer_release(reinterpret_cast<NxrtHubTransfer *>(handle));
}
#endif

extern "C" JNIEXPORT jobjectArray JNICALL
Java_ai_nxrt_Native_ports(JNIEnv *env, jobject, jlong ptr, jboolean output) {
    return guarded<jobjectArray>(env, [&] {
        auto session = reinterpret_cast<NxrtSession *>(ptr);
        size_t count;
        check(env, nxrt_session_port_count(session, output, &count));
        auto type = required(env->FindClass("ai/nxrt/ModelPort"));
        auto ctor = required(env->GetMethodID(type, "<init>", "([BI[JI)V"));
        auto result = required(env->NewObjectArray(arraySize(count), type, nullptr));
        for (size_t i = 0; i < count; ++i) {
            Frame frame(env);
            NxrtPort port;
            check(env, nxrt_session_port(session, output, i, &port, nullptr, 0));
            auto name = bytes(env, port.name, port.name_len);
            jlongArray shape = nullptr;
            if (port.rank >= 0) {
                const auto rank = arraySize(port.rank);
                shape = required(env->NewLongArray(rank));
                if (rank) {
                    std::vector<int64_t> dims(rank);
                    check(env, nxrt_session_port(session, output, i, &port, dims.data(), dims.size()));
                    std::vector<jlong> sizes(dims.begin(), dims.end());
                    env->SetLongArrayRegion(shape, 0, rank, sizes.data());
                    checked(env);
                }
            }
            auto value = required(env->NewObject(type, ctor, name, static_cast<jint>(port.data_type), shape, static_cast<jint>(-1)));
            env->SetObjectArrayElement(result, static_cast<jsize>(i), value);
            checked(env);
        }
        return result;
    });
}

extern "C" JNIEXPORT jboolean JNICALL Java_ai_nxrt_Native_enableActivationMemoryPlan(JNIEnv *env, jobject, jlong ptr) {
    return guarded<jboolean>(env, [&] {
        auto status = nxrt_enable_activation_memory_plan(reinterpret_cast<NxrtSession *>(ptr));
        if (status && nxrt_get_error_code(status) == NXRT_NOT_IMPLEMENTED) {
            nxrt_release_status(status);
            return JNI_FALSE;
        }
        check(env, status);
        return JNI_TRUE;
    });
}

extern "C" JNIEXPORT jobject JNICALL Java_ai_nxrt_Native_diagnostics(JNIEnv *env, jobject, jlong ptr) {
    return guarded<jobject>(env, [&] {
        NxrtSessionDiagnostics d;
        check(env, nxrt_session_diagnostics(reinterpret_cast<NxrtSession *>(ptr), &d));
        auto type = required(env->FindClass("ai/nxrt/SessionDiagnostics"));
        auto ctor = required(env->GetMethodID(type, "<init>", "([BZZJJJJJJJJ)V"));
        return required(env->NewObject(type, ctor, bytes(env, d.device, d.device_len),
            static_cast<jboolean>(d.mixed), static_cast<jboolean>(d.fallback),
            static_cast<jlong>(d.load_ns), static_cast<jlong>(d.runs),
            static_cast<jlong>(d.total_run_ns), static_cast<jlong>(d.last_run_ns),
            static_cast<jlong>(d.cache_hits), static_cast<jlong>(d.cache_misses),
            static_cast<jlong>(d.prebind_hits), static_cast<jlong>(d.planned_activation_bytes)));
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL Java_ai_nxrt_Native_version(JNIEnv *env, jobject) {
    return guarded<jbyteArray>(env, [&] {
        const char *version = nxrt_get_version_string();
        return bytes(env, version, std::strlen(version));
    });
}

extern "C" JNIEXPORT jobject JNICALL Java_ai_nxrt_Native_inspect(JNIEnv *env, jobject, jbyteArray path, jlong limit) {
    return guarded<jobject>(env, [&] {
        NxrtSourceInfo info;
        NxrtDeclarations *raw = nullptr;
        check(env, nxrt_inspect_model(utf8(env, path).c_str(), limit, &info, &raw));
        std::unique_ptr<NxrtDeclarations, decltype(&nxrt_release_declarations)> owned(raw, nxrt_release_declarations);
        auto portType = required(env->FindClass("ai/nxrt/ModelPort"));
        auto portCtor = required(env->GetMethodID(portType, "<init>", "([BI[JI)V"));
        auto read = [&](int output, size_t count) {
            auto result = required(env->NewObjectArray(arraySize(count), portType, nullptr));
            for (size_t i = 0; i < count; ++i) {
                Frame frame(env);
                NxrtDeclaredPort entry;
                check(env, nxrt_declared_port(raw, output, i, &entry));
                const auto &p = entry.port;
                jlongArray shape = nullptr;
                if (p.rank >= 0) {
                    auto rank = arraySize(p.rank);
                    shape = required(env->NewLongArray(rank));
                    if (rank) {
                        std::vector<jlong> dims(entry.dimensions, entry.dimensions + rank);
                        env->SetLongArrayRegion(shape, 0, rank, dims.data());
                        checked(env);
                    }
                }
                auto port = required(env->NewObject(portType, portCtor, bytes(env, p.name, p.name_len),
                    static_cast<jint>(p.data_type), shape, static_cast<jint>(entry.has_initializer)));
                env->SetObjectArrayElement(result, static_cast<jsize>(i), port);
                checked(env);
            }
            return result;
        };
        auto type = required(env->FindClass("ai/nxrt/ModelDeclaration"));
        auto ctor = required(env->GetMethodID(type, "<init>", "(JJJ[Lai/nxrt/ModelPort;[Lai/nxrt/ModelPort;)V"));
        return required(env->NewObject(type, ctor, static_cast<jlong>(info.ir_version),
            static_cast<jlong>(info.default_opset), static_cast<jlong>(info.external_initializer_tensors),
            read(0, info.inputs), read(1, info.outputs)));
    });
}

extern "C" JNIEXPORT jobject JNICALL Java_ai_nxrt_Native_region(JNIEnv *env, jobject, jlong ptr, jlong index) {
    return guarded<jobject>(env, [&] {
        NxrtExecutionRegion region;
        check(env, nxrt_session_region(reinterpret_cast<NxrtSession *>(ptr), static_cast<size_t>(index), &region));
        auto type = required(env->FindClass("ai/nxrt/ExecutionRegion"));
        auto ctor = required(env->GetMethodID(type, "<init>", "([B[BJJ)V"));
        return required(env->NewObject(type, ctor, bytes(env, region.provider, region.provider_len),
            bytes(env, region.device, region.device_len), static_cast<jlong>(region.device_index),
            static_cast<jlong>(region.source_nodes)));
    });
}

extern "C" JNIEXPORT jobject JNICALL Java_ai_nxrt_Native_placement(JNIEnv *env, jobject, jlong ptr) {
    return guarded<jobject>(env, [&] {
        NxrtSessionPlacement p;
        check(env, nxrt_session_placement(reinterpret_cast<NxrtSession *>(ptr), &p));
        auto type = required(env->FindClass("ai/nxrt/SessionPlacement"));
        auto ctor = required(env->GetMethodID(type, "<init>", "([BJZJJ[B)V"));
        return required(env->NewObject(type, ctor, bytes(env, p.device, p.device_len),
            static_cast<jlong>(p.device_index), static_cast<jboolean>(p.mixed),
            static_cast<jlong>(p.regions), static_cast<jlong>(p.transfers),
            bytes(env, p.fallback_reason, p.fallback_reason_len)));
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StateNative_owner(
    JNIEnv *env, jobject, jbyteArray type, jint rows) {
    return guarded<jlong>(env, [&] {
        NxrtStateOwner *owner = nullptr;
        check(env, nxrt_create_state_owner("pkg.nxrt.state", utf8(env, type).c_str(), rows, &owner));
        return reinterpret_cast<jlong>(owner);
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StateNative_open(
    JNIEnv *env, jobject, jbyteArray path, jlong limit, jobjectArray names, jlongArray owners, jlong host) {
    return guarded<jlong>(env, [&] {
        Names keys(env, names);
        auto bindings = namedHandles<NxrtOwnerInput, NxrtStateOwner>(env, keys, owners);
        NxrtInvocation *session = nullptr;
        check(env, nxrt_create_invocation(utf8(env, path).c_str(), limit, bindings.data(), bindings.size(),
                                          reinterpret_cast<NxrtConcurrencyLimiter *>(host), &session));
        return reinterpret_cast<jlong>(session);
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StateNative_initial(
    JNIEnv *env, jobject, jlong session, jbyteArray name, jobjectArray names, jobjectArray fields) {
    return guarded<jlong>(env, [&] {
        auto invocation = reinterpret_cast<NxrtInvocation *>(session);
        auto key = utf8(env, name);
        NxrtState *state = nullptr;
        if (fields) {
            TensorBindings input(env, names, fields);
            check(env, nxrt_initial_fields(invocation, key.c_str(), input.feeds.data(), input.feeds.size(), &state));
        } else {
            check(env, nxrt_empty_state(invocation, key.c_str(), &state));
        }
        return reinterpret_cast<jlong>(state);
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StateNative_invoke(
    JNIEnv *env, jobject, jlong session, jobjectArray names, jobjectArray tensors,
    jobjectArray stateNames, jlongArray states) {
    return guarded<jlong>(env, [&] {
        TensorBindings inputs(env, names, tensors);
        Names keys(env, stateNames);
        auto pins = namedHandles<NxrtStateInput, NxrtState>(env, keys, states);
        NxrtResults *results = nullptr;
        check(env, nxrt_invoke(reinterpret_cast<NxrtInvocation *>(session), inputs.feeds.data(),
                               inputs.feeds.size(), pins.data(), pins.size(), &results));
        return reinterpret_cast<jlong>(results);
    });
}

extern "C" JNIEXPORT jobjectArray JNICALL Java_ai_nxrt_StateNative_tensors(
    JNIEnv *env, jobject, jlong results, jobjectArray names) {
    return guarded<jobjectArray>(env, [&] {
        Names keys(env, names);
        Outputs out(keys.pointers.size());
        for (size_t i = 0; i < keys.pointers.size(); ++i)
            check(env, nxrt_take_tensor(reinterpret_cast<NxrtResults *>(results), keys.pointers[i], &out.values[i]));
        return copyOutputs(env, out);
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StateNative_take(
    JNIEnv *env, jobject, jlong results, jbyteArray name) {
    return guarded<jlong>(env, [&] {
        NxrtState *state = nullptr;
        check(env, nxrt_take_state(reinterpret_cast<NxrtResults *>(results), utf8(env, name).c_str(), &state));
        return reinterpret_cast<jlong>(state);
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StateNative_releaseOwner(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_state_owner(reinterpret_cast<NxrtStateOwner *>(ptr));
}
extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StateNative_releaseState(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_state(reinterpret_cast<NxrtState *>(ptr));
}
extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StateNative_releaseResults(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_results(reinterpret_cast<NxrtResults *>(ptr));
}
extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StateNative_close(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_invocation(reinterpret_cast<NxrtInvocation *>(ptr));
}

#ifdef NXRT_TEXT
#include <nxrt_text.h>

extern "C" JNIEXPORT jlong JNICALL
Java_ai_nxrt_TextNative_create(JNIEnv *env, jobject, jbyteArray json) {
    return guarded<jlong>(env, [&] {
        const auto data = utf8(env, json);
        NxrtTokenizer *handle = nullptr;
        check(env, nxrt_tokenizer_create(reinterpret_cast<const uint8_t *>(data.data()), data.size(), &handle));
        return reinterpret_cast<jlong>(handle);
    });
}

namespace {
template <typename Fn> jbyteArray textResult(JNIEnv *env, Fn operation) {
    return guarded<jbyteArray>(env, [&] {
        Outputs result(1);
        check(env, operation(result.values.data()));
        const void *data;
        size_t size;
        check(env, nxrt_get_tensor_data(result.values[0], &data, &size));
        return bytes(env, data, size);
    });
}
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_TextNative_encode(JNIEnv *env, jobject, jlong handle, jbyteArray input, jboolean add) {
    return textResult(env, [&](NxrtValue **out) {
        const auto text = utf8(env, input);
        return nxrt_tokenizer_encode(reinterpret_cast<NxrtTokenizer *>(handle),
                                     reinterpret_cast<const uint8_t *>(text.data()), text.size(), add, out);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_TextNative_decode(JNIEnv *env, jobject, jlong handle, jlongArray input, jboolean skip) {
    return textResult(env, [&](NxrtValue **out) {
        const auto count = env->GetArrayLength(required(input));
        std::vector<jlong> raw(count);
        if (count) env->GetLongArrayRegion(input, 0, count, raw.data());
        checked(env);
        const std::vector<int64_t> ids(raw.begin(), raw.end());
        return nxrt_tokenizer_decode(reinterpret_cast<NxrtTokenizer *>(handle), ids.data(), ids.size(), skip, out);
    });
}

extern "C" JNIEXPORT void JNICALL
Java_ai_nxrt_TextNative_release(JNIEnv *, jobject, jlong handle) {
    nxrt_tokenizer_release(reinterpret_cast<NxrtTokenizer *>(handle));
}
#endif

#ifdef NXRT_WORKFLOW
#include <nxrt_workflow.h>

namespace {
struct StreamRun {
    NxrtStreamRun *run = nullptr;
    NxrtStreamWait *input = nullptr, *output = nullptr;
    NxrtPreviewLease *lease = nullptr;
    ~StreamRun() {
        nxrt_release_preview_lease(lease);
        nxrt_release_stream_run(run);
        nxrt_release_stream_waiter(input);
        nxrt_release_stream_waiter(output);
    }
};
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_UtteranceNative_open(
        JNIEnv *env, jobject, jbyteArray policy, jint rate, jint limit, jintArray packet) {
    return guarded<jlong>(env, [&] {
        if (rate <= 0 || limit <= 0 || env->GetArrayLength(required(packet)) != 1)
            throw std::invalid_argument("Choose positive utterance rate and sample limit and one packet slot");
        const auto json = utf8(env, policy);
        NxrtUtterances *raw = nullptr;
        size_t size = 0;
        check(env, nxrt_create_utterances(reinterpret_cast<const uint8_t *>(json.data()), json.size(),
              rate, limit, &size, &raw));
        std::unique_ptr<NxrtUtterances, decltype(&nxrt_release_utterances)> stream(raw, nxrt_release_utterances);
        const jint frame = arraySize(size);
        env->SetIntArrayRegion(packet, 0, 1, &frame);
        checked(env);
        return reinterpret_cast<jlong>(stream.release());
    });
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_ai_nxrt_UtteranceNative_push(
        JNIEnv *env, jobject, jlong ptr, jfloatArray pcm, jlongArray info) {
    return guarded<jfloatArray>(env, [&]() -> jfloatArray {
        if (env->GetArrayLength(required(info)) != 3)
            throw std::invalid_argument("Provide three utterance timing slots");
        const auto n = pcm ? env->GetArrayLength(pcm) : 0;
        auto data = n ? required(env->GetFloatArrayElements(pcm, nullptr)) : nullptr;
        NxrtUtterance event{};
        auto error = nxrt_push_utterances(reinterpret_cast<NxrtUtterances *>(ptr), data, n, &event);
        if (data) env->ReleaseFloatArrayElements(pcm, data, JNI_ABORT);
        check(env, error);
        if (!event.samples) return nullptr;
        if (event.end > INT64_MAX) throw std::length_error("Utterance clock exhausted, start a new stream");
        const jlong times[] = {static_cast<jlong>(event.start), static_cast<jlong>(event.end), event.is_final};
        env->SetLongArrayRegion(info, 0, 3, times);
        checked(env);
        const auto size = arraySize(event.count);
        auto audio = required(env->NewFloatArray(size));
        env->SetFloatArrayRegion(audio, 0, size, event.samples);
        checked(env);
        return audio;
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_UtteranceNative_close(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_utterances(reinterpret_cast<NxrtUtterances *>(ptr));
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StreamNative_prepareTensor(
        JNIEnv *env, jobject, jlong model, jbyteArray key, jint mode) {
    guarded<int>(env, [&] {
        const auto entry = key ? utf8(env, key) : std::string();
        check(env, nxrt_prepare_tensor_stream(reinterpret_cast<NxrtModel *>(model), key ? entry.c_str() : nullptr, mode));
        return 0;
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StreamNative_startUpload(
        JNIEnv *env, jobject, jlong model, jbyteArray key, jobjectArray names, jobjectArray values,
        jobjectArray outputs, jint staging, jint items, jint inBytes, jint outBytes) {
    return guarded<jlong>(env, [&] {
        if (staging <= 0 || items <= 0 || inBytes <= 0 || outBytes <= 0)
            throw std::length_error("Use positive upload staging and queue limits");
        TensorBindings fixed(env, names, values);
        Names requested(env, outputs);
        const NxrtStreamLimits limits = {static_cast<size_t>(items), static_cast<size_t>(inBytes),
                                         1, static_cast<size_t>(outBytes)};
        auto holder = std::make_unique<StreamRun>();
        check(env, nxrt_start_upload(reinterpret_cast<NxrtModel *>(model), utf8(env, key).c_str(),
              fixed.feeds.data(), fixed.feeds.size(), requested.pointers.data(), requested.pointers.size(),
              staging, &limits, &holder->run));
        check(env, nxrt_stream_waiter(holder->run, &holder->input));
        check(env, nxrt_stream_waiter(holder->run, &holder->output));
        return reinterpret_cast<jlong>(holder.release());
    });
}

extern "C" JNIEXPORT jboolean JNICALL Java_ai_nxrt_StreamNative_sendChunk(
        JNIEnv *env, jobject, jlong ptr, jlong offset, jobjectArray values) {
    return guarded<jboolean>(env, [&] {
        if (offset < 0 || static_cast<uint64_t>(offset) > SIZE_MAX)
            throw std::length_error("Use a nonnegative upload offset within native indexing limits");
        auto &r = *reinterpret_cast<StreamRun *>(ptr);
        auto input = readTensors(env, 1, required(values));
        for (;;) {
            int32_t status = 0;
            check(env, nxrt_upload_send(r.run, offset, input[0].get(), &status));
            if (status) return status == 1;
            check(env, nxrt_stream_wait(r.input));
        }
    });
}

extern "C" JNIEXPORT jobjectArray JNICALL Java_ai_nxrt_StreamNative_uploadNext(
        JNIEnv *env, jobject, jlong ptr, jint count) {
    return guarded<jobjectArray>(env, [&]() -> jobjectArray {
        if (count <= 0) throw std::length_error("Supply a positive output count");
        auto &r = *reinterpret_cast<StreamRun *>(ptr);
        Outputs outputs(count);
        for (;;) {
            int32_t status = 0;
            check(env, nxrt_upload_next(r.run, outputs.values.data(), outputs.values.size(), &status));
            if (status == 1) return copyOutputs(env, outputs);
            if (status == 3) throw std::length_error("Tensor upload cancelled");
            if (status) return nullptr;
            check(env, nxrt_stream_wait(r.output));
        }
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StreamNative_startMap(
        JNIEnv *env, jobject, jlong model, jbyteArray input, jbyteArray output, jint items, jint inBytes, jint outBytes) {
    return guarded<jlong>(env, [&] {
        if (items <= 0 || inBytes <= 0 || outBytes <= 0)
            throw std::invalid_argument("Supply positive tensor stream queue limits");
        const NxrtStreamLimits limits = { static_cast<size_t>(items), static_cast<size_t>(inBytes),
                                          static_cast<size_t>(items), static_cast<size_t>(outBytes) };
        auto holder = std::make_unique<StreamRun>();
        check(env, nxrt_start_tensor_stream(reinterpret_cast<NxrtModel *>(model), utf8(env, input).c_str(),
              utf8(env, output).c_str(), &limits, &holder->run));
        check(env, nxrt_stream_waiter(holder->run, &holder->input));
        check(env, nxrt_stream_waiter(holder->run, &holder->output));
        return reinterpret_cast<jlong>(holder.release());
    });
}

extern "C" JNIEXPORT jboolean JNICALL Java_ai_nxrt_StreamNative_sendTensor(
        JNIEnv *env, jobject, jlong ptr, jobjectArray values) {
    return guarded<jboolean>(env, [&] {
        auto &r = *reinterpret_cast<StreamRun *>(ptr);
        auto input = readTensors(env, 1, required(values));
        for (;;) {
            int32_t status = 0;
            check(env, nxrt_stream_send_tensor(r.run, input[0].get(), &status));
            if (status) return status == 1;
            check(env, nxrt_stream_wait(r.input));
        }
    });
}

extern "C" JNIEXPORT jobject JNICALL Java_ai_nxrt_StreamNative_nextTensor(
        JNIEnv *env, jobject, jlong ptr) {
    return guarded<jobject>(env, [&]() -> jobject {
        auto &r = *reinterpret_cast<StreamRun *>(ptr);
        Outputs result(1);
        for (;;) {
            int32_t status = 0;
            check(env, nxrt_stream_next_tensor(r.run, &result.values[0], &status));
            if (status == 1) return required(env->GetObjectArrayElement(copyOutputs(env, result), 0));
            if (status == 3) throw std::runtime_error("Tensor stream cancelled");
            if (status) return nullptr;
            check(env, nxrt_stream_wait(r.output));
        }
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StreamNative_prepareTransducer(JNIEnv *env, jobject, jlong model) {
    guarded<int>(env, [&] {
        check(env, nxrt_prepare_transducer(reinterpret_cast<NxrtModel *>(model)));
        return 0;
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StreamNative_startTransducer(
    JNIEnv *env, jobject, jlong model, jint rate, jint window, jint gap, jint items, jint input, jint output) {
    return guarded<jlong>(env, [&] {
        if (rate <= 0 || window <= 0 || gap < 0 || items <= 0 || input <= 0 || output <= 0)
            throw std::invalid_argument("Use a nonnegative blank gap and positive transducer limits and sample rate");
        const NxrtStreamLimits limits = {static_cast<size_t>(items), static_cast<size_t>(input),
                                         static_cast<size_t>(items), static_cast<size_t>(output)};
        auto holder = std::make_unique<StreamRun>();
        check(env, nxrt_start_transducer(reinterpret_cast<NxrtModel *>(model), rate, window, gap, &limits, &holder->run));
        check(env, nxrt_stream_waiter(holder->run, &holder->input));
        check(env, nxrt_stream_waiter(holder->run, &holder->output));
        return reinterpret_cast<jlong>(holder.release());
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StreamNative_prepareCompletion(JNIEnv *env, jobject, jlong model) {
    guarded<int>(env, [&] {
        check(env, nxrt_prepare_completion(reinterpret_cast<NxrtModel *>(model)));
        return 0;
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StreamNative_startCompletion(
    JNIEnv *env, jobject, jlong model, jbyteArray key, jbyteArray prompt, jbyteArray sampling,
    jint renderedBytes, jlong operations, jbyteArray tools, jboolean renderText, jint maxPrompt, jint maxNew, jint items, jint output) {
    return guarded<jlong>(env, [&] {
        if (maxPrompt <= 0 || maxNew <= 0 || items <= 0 || output <= 0)
            throw std::invalid_argument("Use positive completion token and queue limits");
        const auto text = utf8(env, prompt);
        auto holder = std::make_unique<StreamRun>();
        const auto policy = utf8(env, sampling);
        const auto declarations = tools ? utf8(env, tools) : std::string{};
        const bool chat = renderedBytes || operations || tools;
        if (chat && (renderedBytes <= 0 || operations <= 0))
            throw std::invalid_argument("Use positive chat byte and operation limits");
        const NxrtChatOptions options{static_cast<size_t>(renderedBytes), static_cast<uint64_t>(operations),
                                      tools ? declarations.c_str() : nullptr};
        check(env, nxrt_start_completion(reinterpret_cast<NxrtModel *>(model), key ? utf8(env, key).c_str() : nullptr,
            chat ? &options : nullptr, reinterpret_cast<const uint8_t *>(text.data()), text.size(),
            reinterpret_cast<const uint8_t *>(policy.data()), policy.size(), renderText, maxPrompt, maxNew, items, output, &holder->run));
        check(env, nxrt_stream_waiter(holder->run, &holder->input));
        check(env, nxrt_stream_waiter(holder->run, &holder->output));
        return reinterpret_cast<jlong>(holder.release());
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL Java_ai_nxrt_StreamNative_nextStep(
    JNIEnv *env, jobject, jlong ptr, jlongArray header) {
    return guarded<jbyteArray>(env, [&]() -> jbyteArray {
        auto &r = *reinterpret_cast<StreamRun *>(ptr);
        for (;;) {
            NxrtTextStep *step = nullptr;
            NxrtStepInfo info{};
            int32_t status = 0;
            check(env, nxrt_text_next(r.run, &step, &info, &status));
            if (!status) {
                check(env, nxrt_stream_wait(r.output));
                continue;
            }
            std::unique_ptr<NxrtTextStep, decltype(&nxrt_release_text_step)>
                release(step, nxrt_release_text_step);
            const jlong fields[] = {status, static_cast<jlong>(info.elapsed_ns), info.flushing,
                info.operation, info.token, info.stopped, info.changed, static_cast<jlong>(info.rows),
                static_cast<jlong>(info.feedback_bytes)};
            env->SetLongArrayRegion(required(header), 0, sizeof(fields) / sizeof(jlong), fields);
            checked(env);
            return step ? bytes(env, info.text, info.text_len) : nullptr;
        }
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StreamNative_prepare(JNIEnv *env, jobject, jlong model) {
    guarded<int>(env, [&] {
        check(env, nxrt_prepare_speech(reinterpret_cast<NxrtModel *>(model)));
        return 0;
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StreamNative_start(
    JNIEnv *env, jobject, jlong model, jlong origin, jint rate, jbyteArray language, jbyteArray mode,
    jboolean timing, jboolean resample, jint samples, jint items, jint input, jint output) {
    return guarded<jlong>(env, [&] {
        if (origin < 0 || rate <= 0 || samples <= 0 || items <= 0 || input <= 0 || output <= 0)
            throw std::invalid_argument("Invalid speech sample clock or queue limits");
        const auto lang = language ? utf8(env, language) : std::string();
        const auto style = mode ? utf8(env, mode) : std::string();
        const NxrtSpeechOptions options = {
            static_cast<uint64_t>(origin), static_cast<uint32_t>(rate),
            language ? lang.c_str() : nullptr, mode ? style.c_str() : nullptr, timing, resample,
            static_cast<size_t>(samples), static_cast<size_t>(items), static_cast<size_t>(input),
            static_cast<size_t>(items), static_cast<size_t>(output)
        };
        auto holder = std::make_unique<StreamRun>();
        check(env, nxrt_start_speech(reinterpret_cast<NxrtModel *>(model), &options, &holder->run));
        check(env, nxrt_stream_waiter(holder->run, &holder->input));
        check(env, nxrt_stream_waiter(holder->run, &holder->output));
        return reinterpret_cast<jlong>(holder.release());
    });
}

extern "C" JNIEXPORT jboolean JNICALL Java_ai_nxrt_StreamNative_send(
    JNIEnv *env, jobject, jlong ptr, jlong position, jfloatArray pcm) {
    return guarded<jboolean>(env, [&] {
        auto &r = *reinterpret_cast<StreamRun *>(ptr);
        const auto n = env->GetArrayLength(required(pcm));
        for (;;) {
            int32_t status = 0;
            auto data = required(env->GetFloatArrayElements(pcm, nullptr));
            auto error = nxrt_speech_send(r.run, position, data, n, &status);
            env->ReleaseFloatArrayElements(pcm, data, JNI_ABORT);
            check(env, error);
            if (status != 0) return status == 1;
            check(env, nxrt_stream_wait(r.input));
        }
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StreamNative_finish(JNIEnv *env, jobject, jlong ptr) {
    guarded<int>(env, [&] {
        check(env, nxrt_stream_finish(reinterpret_cast<StreamRun *>(ptr)->run));
        return 0;
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StreamNative_cancel(JNIEnv *env, jobject, jlong ptr) {
    guarded<int>(env, [&] {
        check(env, nxrt_stream_cancel(reinterpret_cast<StreamRun *>(ptr)->output));
        return 0;
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StreamNative_next(JNIEnv *env, jobject, jlong ptr) {
    return guarded<jlong>(env, [&]() -> jlong {
        auto &r = *reinterpret_cast<StreamRun *>(ptr);
        for (;;) {
            NxrtCaption *caption = nullptr;
            int32_t status = 0;
            check(env, nxrt_speech_next(r.run, &caption, &status));
            if (caption) return reinterpret_cast<jlong>(caption);
            if (status != 0) return status == 3 ? -1 : 0;
            check(env, nxrt_stream_wait(r.output));
        }
    });
}

extern "C" JNIEXPORT jlongArray JNICALL Java_ai_nxrt_StreamNative_info(JNIEnv *env, jobject, jlong ptr) {
    return guarded<jlongArray>(env, [&] {
        NxrtCaptionInfo info{};
        check(env, nxrt_caption_info(reinterpret_cast<NxrtCaption *>(ptr), &info));
        const jlong values[] = {static_cast<jlong>(info.context_start), static_cast<jlong>(info.coverage_start),
            static_cast<jlong>(info.end), info.sample_rate, info.stop, info.has_timing ? arraySize(info.units) : -1};
        auto array = required(env->NewLongArray(6));
        env->SetLongArrayRegion(array, 0, 6, values);
        checked(env);
        return array;
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL Java_ai_nxrt_StreamNative_text(
    JNIEnv *env, jobject, jlong ptr, jint index, jlongArray range) {
    return guarded<jbyteArray>(env, [&] {
        auto caption = reinterpret_cast<NxrtCaption *>(ptr);
        if (index == -1) {
            NxrtCaptionInfo info{};
            check(env, nxrt_caption_info(caption, &info));
            return bytes(env, info.text, info.text_len);
        }
        uint64_t start, end;
        const uint8_t *text = nullptr;
        size_t length = 0;
        check(env, nxrt_caption_unit(caption, index, &start, &end, &text, &length));
        const jlong offsets[] = {static_cast<jlong>(start), static_cast<jlong>(end)};
        env->SetLongArrayRegion(required(range), 0, 2, offsets);
        checked(env);
        return bytes(env, text, length);
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StreamNative_release(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_caption(reinterpret_cast<NxrtCaption *>(ptr));
}
extern "C" JNIEXPORT jlongArray JNICALL Java_ai_nxrt_StreamNative_close(
        JNIEnv *env, jobject, jlong ptr, jboolean collect) {
    std::unique_ptr<StreamRun> holder(reinterpret_cast<StreamRun *>(ptr));
    if (!collect) return nullptr;
    return guarded<jlongArray>(env, [&] {
        nxrt_release_stream_run(holder->run);
        holder->run = nullptr;
        NxrtStreamMetrics m{};
        check(env, nxrt_stream_metrics(holder->output, &m));
        const auto count = [](uint64_t n) {
            return n > INT64_MAX ? INT64_MAX : static_cast<jlong>(n);
        };
        const jlong values[] = {
            count(m.input_peak_items), count(m.input_peak_bytes), count(m.input_accepted), count(m.input_blocked),
            count(m.output_peak_items), count(m.output_peak_bytes), count(m.output_accepted), count(m.output_blocked),
            m.first_publication_ns, m.cancellation_to_outcome_ns};
        auto array = required(env->NewLongArray(10));
        env->SetLongArrayRegion(array, 0, 10, values);
        checked(env);
        return array;
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_ModelNative_inspect(
    JNIEnv *env, jobject, jbyteArray path, jlong limit, jlong host, jbyteArray device, jboolean fallback,
    jobjectArray disabledDrivers) {
    return guarded<jlong>(env, [&] {
        NxrtSessionOptions *raw = nullptr;
        check(env, nxrt_create_session_options(&raw));
        std::unique_ptr<NxrtSessionOptions, decltype(&nxrt_release_session_options)>
            options(raw, nxrt_release_session_options);
        if (host) check(env, nxrt_set_session_concurrency_limiter(raw, reinterpret_cast<NxrtConcurrencyLimiter *>(host)));
        if (limit) check(env, nxrt_limit_model_load_bytes(raw, static_cast<size_t>(limit)));
        if (device) check(env, nxrt_set_session_device(raw, utf8(env, device).c_str(), fallback));
        NxrtModel *model = nullptr;
        const Names drivers(env, disabledDrivers);
        check(env, nxrt_inspect_workflow_model(utf8(env, path).c_str(), raw,
                                               drivers.pointers.data(), drivers.pointers.size(), &model));
        return reinterpret_cast<jlong>(model);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL Java_ai_nxrt_ModelNative_descriptors(JNIEnv *env, jobject, jlong ptr) {
    return guarded<jbyteArray>(env, [&] {
        const uint8_t *data = nullptr;
        size_t size = 0;
        check(env, nxrt_workflow_model_descriptors(reinterpret_cast<NxrtModel *>(ptr), &data, &size));
        return bytes(env, data, size);
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_ModelNative_prepare(
    JNIEnv *env, jobject, jlong ptr, jbyteArray key, jbyteArray contract, jint version) {
    guarded<int>(env, [&] {
        check(env, nxrt_prepare_tensor_model(reinterpret_cast<NxrtModel *>(ptr),
                                             key ? utf8(env, key).c_str() : nullptr,
                                             utf8(env, contract).c_str(), static_cast<uint32_t>(version)));
        return 0;
    });
}

extern "C" JNIEXPORT jobjectArray JNICALL Java_ai_nxrt_ModelNative_run(
    JNIEnv *env, jobject, jlong ptr, jbyteArray projection, jobjectArray names, jobjectArray tensors,
    jobjectArray outputs) {
    return guarded<jobjectArray>(env, [&] {
        const auto key = projection ? utf8(env, projection) : std::string{};
        return run(env, reinterpret_cast<NxrtModel *>(ptr), names, tensors, outputs,
                   [&](NxrtModel *model, auto... args) {
                       return nxrt_run_tensor_model(model, projection ? key.c_str() : nullptr, args...);
                   });
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_ModelNative_publish(
    JNIEnv *env, jobject, jlong ptr, jobjectArray names, jobjectArray values, jint items, jint limit) {
    return guarded<jlong>(env, [&] {
        if (items <= 0 || limit <= 0) throw std::length_error("Use positive journal limits");
        TensorBindings inputs(env, names, values);
        NxrtJournal *journal = nullptr;
        check(env, nxrt_run_publications(reinterpret_cast<NxrtModel *>(ptr), inputs.feeds.data(),
                                         inputs.feeds.size(), items, limit, &journal));
        return reinterpret_cast<jlong>(journal);
    });
}

static jobjectArray copyPublication(JNIEnv *env, jlongArray header, const NxrtPublication &row) {
        Outputs payload(1);
        payload.values[0] = row.payload;
        if (row.kind == 0) return nullptr;
        const jlong fields[] = {row.kind, row.operation, row.provisional,
            static_cast<jlong>(row.sequence), static_cast<jlong>(row.revision),
            static_cast<jlong>(row.lineage), static_cast<jlong>(row.base),
            static_cast<jlong>(row.transaction), static_cast<jlong>(row.baseline)};
        env->SetLongArrayRegion(required(header), 0, sizeof(fields) / sizeof(jlong), fields);
        checked(env);
        auto result = required(env->NewObjectArray(3, required(env->FindClass("java/lang/Object")), nullptr));
        env->SetObjectArrayElement(result, 0, bytes(env, row.output, row.output_len));
        checked(env);
        env->SetObjectArrayElement(result, 1, bytes(env, row.stream, row.stream_len));
        checked(env);
        if (row.payload) {
            auto tensor = required(env->GetObjectArrayElement(copyOutputs(env, payload), 0));
            env->SetObjectArrayElement(result, 2, tensor);
            checked(env);
        }
        return result;
}

extern "C" JNIEXPORT jobjectArray JNICALL Java_ai_nxrt_ModelNative_next(
    JNIEnv *env, jobject, jlong ptr, jlongArray header) {
    return guarded<jobjectArray>(env, [&] {
        NxrtPublication row{};
        check(env, nxrt_next_publication(reinterpret_cast<NxrtJournal *>(ptr), &row));
        return copyPublication(env, header, row);
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_StreamNative_preparePreview(
        JNIEnv *env, jobject, jlong ptr, jbyteArray key) {
    guarded<int>(env, [&] {
        const auto entry = key ? utf8(env, key) : std::string();
        check(env, nxrt_prepare_preview(reinterpret_cast<NxrtModel *>(ptr), key ? entry.c_str() : nullptr));
        return 0;
    });
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_StreamNative_startPreview(
        JNIEnv *env, jobject, jlong ptr, jobjectArray names, jobjectArray values,
        jint items, jint limit, jint queueItems, jint queueBytes) {
    return guarded<jlong>(env, [&] {
        if (items <= 0 || limit <= 0 || queueItems <= 0 || queueBytes <= 0)
            throw std::length_error("Use positive preview queue and journal limits");
        TensorBindings inputs(env, names, values);
        auto holder = std::make_unique<StreamRun>();
        check(env, nxrt_start_preview(reinterpret_cast<NxrtModel *>(ptr), inputs.feeds.data(),
              inputs.feeds.size(), items, limit, queueItems, queueBytes, &holder->run));
        check(env, nxrt_stream_waiter(holder->run, &holder->output));
        return reinterpret_cast<jlong>(holder.release());
    });
}

extern "C" JNIEXPORT jobjectArray JNICALL Java_ai_nxrt_StreamNative_previewNext(
        JNIEnv *env, jobject, jlong ptr, jlongArray header) {
    return guarded<jobjectArray>(env, [&]() -> jobjectArray {
        auto &r = *reinterpret_cast<StreamRun *>(ptr);
        nxrt_release_preview_lease(r.lease);
        r.lease = nullptr;
        for (;;) {
            NxrtPublication row{};
            int32_t status = 0;
            check(env, nxrt_preview_next(r.run, &r.lease, &row, &status));
            if (status == 1) return copyPublication(env, header, row);
            if (status == 2) return nullptr;
            check(env, nxrt_stream_wait(r.output));
        }
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL Java_ai_nxrt_StreamNative_decision(
        JNIEnv *env, jobject, jlong ptr, jlongArray header) {
    return guarded<jbyteArray>(env, [&]() -> jbyteArray {
        auto &r = *reinterpret_cast<StreamRun *>(ptr);
        NxrtDecision d{};
        for (;;) {
            check(env, nxrt_preview_decision(r.run, &d));
            if (d.kind) break;
            check(env, nxrt_stream_wait(r.output));
        }
        const jlong fields[] = {d.kind, d.reason, static_cast<jlong>(d.transaction),
            static_cast<jlong>(d.baseline), arraySize(d.streams)};
        env->SetLongArrayRegion(required(header), 0, 5, fields);
        checked(env);
        int32_t status, hasEnd;
        uint64_t end;
        std::unique_ptr<NxrtStatus, decltype(&nxrt_release_status)> error(
            nxrt_stream_outcome(r.output, &status, &hasEnd, &end), nxrt_release_status);
        if (!error) return nullptr;
        auto message = nxrt_get_error_message(error.get());
        return bytes(env, message, std::strlen(message));
    });
}

extern "C" JNIEXPORT jobjectArray JNICALL Java_ai_nxrt_StreamNative_cursor(
        JNIEnv *env, jobject, jlong ptr, jint index, jlongArray header) {
    return guarded<jobjectArray>(env, [&] {
        NxrtBaselineCursor c{};
        check(env, nxrt_preview_cursor(reinterpret_cast<StreamRun *>(ptr)->run, index, &c));
        const jlong fields[] = {static_cast<jlong>(c.head), static_cast<jlong>(c.sequence),
            static_cast<jlong>(c.lineage), c.closed};
        env->SetLongArrayRegion(required(header), 0, 4, fields);
        checked(env);
        auto result = required(env->NewObjectArray(2, required(env->FindClass("[B")), nullptr));
        env->SetObjectArrayElement(result, 0, bytes(env, c.output, c.output_len));
        checked(env);
        env->SetObjectArrayElement(result, 1, bytes(env, c.stream, c.stream_len));
        checked(env);
        return result;
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_ModelNative_releaseJournal(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_journal(reinterpret_cast<NxrtJournal *>(ptr));
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_ModelNative_close(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_workflow_model(reinterpret_cast<NxrtModel *>(ptr));
}

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_WorkflowNative_open(
    JNIEnv *env, jobject, jbyteArray path, jbyteArray entry, jint capacity,
    jboolean feedback, jlong limit, jlong host) {
    return guarded<jlong>(env, [&] {
        NxrtSessionOptions *raw = nullptr;
        check(env, nxrt_create_session_options(&raw));
        std::unique_ptr<NxrtSessionOptions, decltype(&nxrt_release_session_options)>
            options(raw, nxrt_release_session_options);
        if (host) check(env, nxrt_set_session_concurrency_limiter(raw, reinterpret_cast<NxrtConcurrencyLimiter *>(host)));
        if (limit) check(env, nxrt_limit_model_load_bytes(raw, static_cast<size_t>(limit)));
        NxrtWorkflow *workflow = nullptr;
        check(env, nxrt_create_workflow(utf8(env, path).c_str(), entry ? utf8(env, entry).c_str() : nullptr,
                                        capacity, feedback, raw, &workflow));
        return reinterpret_cast<jlong>(workflow);
    });
}

extern "C" JNIEXPORT jobjectArray JNICALL Java_ai_nxrt_WorkflowNative_run(
    JNIEnv *env, jobject, jlong ptr, jobjectArray names, jobjectArray tensors, jobjectArray outputs) {
    return guarded<jobjectArray>(env, [&] {
        return run(env, reinterpret_cast<NxrtWorkflow *>(ptr), names, tensors, outputs, nxrt_run_workflow);
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_WorkflowNative_reset(JNIEnv *env, jobject, jlong ptr) {
    guarded<int>(env, [&] {
        check(env, nxrt_reset_workflow(reinterpret_cast<NxrtWorkflow *>(ptr)));
        return 0;
    });
}

extern "C" JNIEXPORT jlongArray JNICALL Java_ai_nxrt_WorkflowNative_info(JNIEnv *env, jobject, jlong ptr, jlong token) {
    return guarded<jlongArray>(env, [&] {
        size_t vocab, bytes;
        int32_t stop;
        check(env, nxrt_workflow_info(reinterpret_cast<NxrtWorkflow *>(ptr), token, &vocab, &stop, &bytes));
        const jlong fields[] = {arraySize(vocab), stop, static_cast<jlong>(bytes)};
        auto result = required(env->NewLongArray(3));
        env->SetLongArrayRegion(result, 0, 3, fields);
        checked(env);
        return result;
    });
}

extern "C" JNIEXPORT void JNICALL Java_ai_nxrt_WorkflowNative_close(JNIEnv *, jobject, jlong ptr) {
    nxrt_release_workflow(reinterpret_cast<NxrtWorkflow *>(ptr));
}

#endif

#ifdef NXRT_GENAI
#include <onnx_genai.h>

namespace {
void generationFailure(JNIEnv *env) {
    const auto *error = oge_last_error();
    if (!error) error = "NXRT generation failed without an error message";
    auto type = required(env->FindClass("ai/nxrt/NxrtException"));
    auto ctor = required(env->GetMethodID(type, "<init>", "(I[B)V"));
    auto detail = bytes(env, error, std::strlen(error));
    auto exc = required(env->NewObject(type, ctor, static_cast<jint>(OGE_FINISH_ERROR), detail));
    env->Throw(static_cast<jthrowable>(exc));
    throw PendingException{};
}

struct TokenSink {
    JNIEnv *env;
    jobject sink;
    jmethodID receive;
};

uint8_t deliverToken(void *context, uint32_t id, const uint8_t *text, size_t length) noexcept {
    auto &receiver = *static_cast<TokenSink *>(context);
    auto env = receiver.env;
    return guarded<uint8_t>(env, [&]() -> uint8_t {
        Frame frame(env);
        auto delta = bytes(env, text, length);
        auto accepted = env->CallBooleanMethod(receiver.sink, receiver.receive, static_cast<jint>(id), delta);
        checked(env);
        return accepted ? 1 : 0;
    });
}

const char *finishReason(OgeFinish value) {
    switch (value) {
    case OGE_FINISH_EOS: return "EOS";
    case OGE_FINISH_LENGTH: return "LENGTH";
    case OGE_FINISH_MAX_TOKENS: return "MAX_TOKENS";
    case OGE_FINISH_STOP_SEQUENCE: return "STOP_SEQUENCE";
    case OGE_FINISH_INDENTATION_LIMIT: return "INDENTATION_LIMIT";
    case OGE_FINISH_PREDICTION_TIME_LIMIT: return "PREDICTION_TIME_LIMIT";
    case OGE_FINISH_TOOL_CALLS: return "TOOL_CALLS";
    default: return "OTHER";
    }
}
} // namespace

extern "C" JNIEXPORT jlongArray JNICALL
Java_ai_nxrt_GenerationNative_previewPackage(JNIEnv *env, jobject, jbyteArray tail, jlong total) {
    return guarded<jlongArray>(env, [&] {
        const auto count = env->GetArrayLength(tail);
        if (count <= 0 || count > 262144 || total < count)
            throw std::invalid_argument("Invalid package preview size");
        std::vector<uint8_t> buffer(count);
        env->GetByteArrayRegion(tail, 0, count, reinterpret_cast<jbyte *>(buffer.data()));
        checked(env);
        OgePackagePreview preview{};
        if (!oge_preview_package(buffer.data(), buffer.size(), total, &preview)) generationFailure(env);
        const jlong fields[] = {static_cast<jlong>(preview.entries), static_cast<jlong>(preview.declared_bytes),
                                preview.has_manifest, static_cast<jlong>(preview.metadata_documents)};
        auto result = required(env->NewLongArray(4));
        env->SetLongArrayRegion(result, 0, 4, fields);
        checked(env);
        return result;
    });
}

extern "C" JNIEXPORT void JNICALL
Java_ai_nxrt_GenerationNative_checkTextGeneration(JNIEnv *env, jobject, jbyteArray input) {
    guarded<jint>(env, [&] {
        const auto path = utf8(env, input);
        if (!oge_check_text_generation(path.c_str())) generationFailure(env);
        return 0;
    });
}

extern "C" JNIEXPORT jlong JNICALL
Java_ai_nxrt_GenerationNative_open(JNIEnv *env, jobject, jbyteArray input) {
    return guarded<jlong>(env, [&] {
        const auto path = utf8(env, input);
        auto *engine = oge_engine_load(path.c_str());
        if (!engine) generationFailure(env);
        return reinterpret_cast<jlong>(engine);
    });
}

extern "C" JNIEXPORT jlong JNICALL
Java_ai_nxrt_GenerationNative_request(JNIEnv *env, jobject, jlong engine) {
    return guarded<jlong>(env, [&] {
        auto *handle = oge_generation_new(reinterpret_cast<OgeEngine *>(engine));
        if (!handle) generationFailure(env);
        return reinterpret_cast<jlong>(handle);
    });
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_nxrt_GenerationNative_streamPrompt(JNIEnv *env, jobject, jlong engine, jlong handle,
                                          jbyteArray input, jint limit, jboolean chat, jobject sink) {
    return guarded<jbyteArray>(env, [&]() -> jbyteArray {
        const auto prompt = utf8(env, input);
        auto type = required(env->GetObjectClass(required(sink)));
        TokenSink receiver{env, sink, required(env->GetMethodID(type, "receive", "(I[B)Z"))};
        const auto stream = chat ? oge_engine_stream_chat : oge_engine_stream;
        const auto result = stream(
            reinterpret_cast<OgeEngine *>(engine), reinterpret_cast<OgeGeneration *>(handle),
            reinterpret_cast<const uint8_t *>(prompt.c_str()), prompt.size(),
            static_cast<size_t>(limit), deliverToken, &receiver);
        checked(env);
        if (result == OGE_FINISH_ERROR) generationFailure(env);
        if (result == OGE_FINISH_CANCELLED) return nullptr;
        auto reason = finishReason(result);
        return bytes(env, reason, std::strlen(reason));
    });
}

extern "C" JNIEXPORT void JNICALL
Java_ai_nxrt_GenerationNative_cancel(JNIEnv *, jobject, jlong handle) {
    oge_generation_cancel(reinterpret_cast<OgeGeneration *>(handle));
}
extern "C" JNIEXPORT void JNICALL
Java_ai_nxrt_GenerationNative_release(JNIEnv *, jobject, jlong handle) {
    oge_generation_free(reinterpret_cast<OgeGeneration *>(handle));
}
extern "C" JNIEXPORT void JNICALL
Java_ai_nxrt_GenerationNative_close(JNIEnv *, jobject, jlong engine) {
    oge_engine_free(reinterpret_cast<OgeEngine *>(engine));
}
#endif
