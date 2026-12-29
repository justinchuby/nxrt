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

jobjectArray run(JNIEnv *env, NxrtSession *session, jobjectArray names, jobjectArray tensors,
                 jobjectArray outputs) {
    const Names input(env, names), output(env, outputs);
    const jsize count = env->GetArrayLength(tensors);
    if (static_cast<size_t>(count) != input.pointers.size())
        throw std::length_error("Provide one tensor for each NXRT input name");

    auto type = required(env->FindClass("ai/nxrt/Tensor"));
    auto dtype = required(env->GetFieldID(type, "dtype", "I"));
    auto shape = required(env->GetFieldID(type, "shape", "[J"));
    auto data = required(env->GetFieldID(type, "data", "[B"));
    auto ctor = required(env->GetMethodID(type, "<init>", "(I[J[B)V"));

    std::vector<std::unique_ptr<NxrtValue, decltype(&nxrt_release_value)>> owned;
    std::vector<const NxrtValue *> inputs;
    owned.reserve(count);
    inputs.reserve(count);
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
        inputs.push_back(value);
    }

    Outputs result(output.pointers.size());
    check(env, nxrt_run(session, input.pointers.data(), inputs.data(), inputs.size(),
                        output.pointers.data(), result.values.size(), result.values.data()));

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
} // namespace

extern "C" JNIEXPORT jlong JNICALL Java_ai_nxrt_Native_open(JNIEnv *env, jobject, jbyteArray path, jboolean diagnostics, jlong limit,
                                                               jbyteArray device, jboolean fallback) {
    return guarded<jlong>(env, [&] {
        NxrtSession *session = nullptr;
        auto model = utf8(env, path);
        if (diagnostics || limit || device) {
            NxrtSessionOptions *raw = nullptr;
            check(env, nxrt_create_session_options(&raw));
            std::unique_ptr<NxrtSessionOptions, decltype(&nxrt_release_session_options)>
                options(raw, nxrt_release_session_options);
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
        return run(env, reinterpret_cast<NxrtSession *>(ptr), names, tensors, outputs);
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
        return nxrt_hub_resolve(utf8(env, repo).c_str(), utf8(env, rev).c_str(), utf8(env, file).c_str(),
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
