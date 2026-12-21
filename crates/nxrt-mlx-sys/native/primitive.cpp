// MLX exposes Primitive, CommandEncoder and the backing Metal device only in
// C++. The Rust payload owns the shape rules, specialization and dispatch
// sequence.
#include "primitive.h"
#include <cstdio>
#include <deque>
#include <dispatch/dispatch.h>
#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>
#include <stdexcept>

namespace mx = mlx::core;
namespace {
template <class F> int guard(NxrtMlxError *error, F body) noexcept {
  try {
    body();
    return 0;
  } catch (const std::exception &e) {
    std::snprintf(error->message, sizeof(error->message), "%s", e.what());
  } catch (...) {
    std::snprintf(error->message, sizeof(error->message),
                  "unknown MLX exception");
  }
  return 1;
}
mx::array &unwrap(mlx_array a) {
  if (!a.ctx)
    throw std::invalid_argument("empty MLX array handle");
  return *static_cast<mx::array *>(a.ctx);
}
mx::Stream &unwrap(mlx_stream s) {
  if (!s.ctx)
    throw std::invalid_argument("empty MLX stream handle");
  return *static_cast<mx::Stream *>(s.ctx);
}
mx::Dtype dtype(mlx_dtype d) {
  return mx::Dtype(static_cast<mx::Dtype::Val>(d), mlx_dtype_size(d));
}
using Arrays = std::vector<mx::array>;
using Inner = std::shared_ptr<mx::Primitive>;
std::vector<mlx_array> views(const Arrays &arrays) {
  std::vector<mlx_array> handles;
  handles.reserve(arrays.size());
  for (const auto &a : arrays)
    handles.push_back({const_cast<mx::array *>(&a)});
  return handles;
}
struct Outputs {
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> types;
};
struct Evaluation {
  const Arrays &inputs;
  Arrays &outputs;
  mx::Stream stream;
  std::deque<mx::array> scratch;
  auto &encoder() { return mx::metal::get_command_encoder(stream); }
  auto &device() { return mx::metal::device(stream.device); }
};
Evaluation &eval(void *p) { return *static_cast<Evaluation *>(p); }

class Primitive final : public mx::Primitive {
  NxrtMlxPrimitive api;
  std::shared_ptr<void> owner;

public:
  Primitive(mx::Stream stream, NxrtMlxPrimitive api,
            std::shared_ptr<void> owner)
      : mx::Primitive(stream), api(api), owner(std::move(owner)) {}
  const char *name() const override { return api.name; }
  bool is_equivalent(const mx::Primitive &other) const override {
    auto p = dynamic_cast<const Primitive *>(&other);
    return p && api.equal == p->api.equal && api.equal(api.state, p->api.state);
  }
  Outputs infer(const Arrays &inputs) const {
    Outputs result;
    auto handles = views(inputs);
    NxrtMlxError error{};
    if (api.infer(api.state, handles.data(), handles.size(), &result, &error))
      throw std::runtime_error(error.message);
    return result;
  }
  std::vector<mx::Shape> output_shapes(const Arrays &inputs) override {
    return infer(inputs).shapes;
  }
  void eval_cpu(const Arrays &, Arrays &) override {
    throw std::runtime_error(std::string(name()) + " requires a Metal stream");
  }
  void eval_gpu(const Arrays &inputs, Arrays &outputs) override {
    Evaluation ctx{inputs, outputs, stream(), {}};
    auto in = views(inputs), out = views(outputs);
    NxrtMlxError error{};
    if (api.encode(api.state, in.data(), in.size(), out.data(), out.size(),
                   &ctx, &error))
      throw std::runtime_error(error.message);
  }
};
} // namespace

int nxrt_mlx_apply(NxrtMlxPrimitive api, mlx_stream stream,
                   const mlx_array *args, size_t n, mlx_array *results,
                   size_t count, NxrtMlxError *error) {
  return guard(error, [&] {
    std::shared_ptr<void> owner(api.state, api.release);
    auto op =
        std::make_shared<Primitive>(unwrap(stream), api, std::move(owner));
    Arrays inputs;
    inputs.reserve(n);
    for (size_t i = 0; i < n; ++i)
      inputs.push_back(unwrap(args[i]));
    auto spec = op->infer(inputs);
    if (spec.shapes.size() != count)
      throw std::invalid_argument("MLX output count mismatch");
    auto out =
        mx::array::make_arrays(std::move(spec.shapes), spec.types, op, inputs);
    for (size_t i = 0; i < count; ++i)
      results[i].ctx = new mx::array(std::move(out[i]));
  });
}
int nxrt_mlx_output(void *sink, const int *dims, size_t rank, mlx_dtype type,
                    NxrtMlxError *error) {
  return guard(error, [&] {
    auto &out = *static_cast<Outputs *>(sink);
    out.shapes.emplace_back(dims, dims + rank);
    out.types.push_back(dtype(type));
  });
}
int nxrt_mlx_capture(mlx_array graph, void **handle, NxrtMlxError *error) {
  return guard(error, [&] {
    auto p = unwrap(graph).primitive_ptr();
    if (!p)
      throw std::invalid_argument("expected an unevaluated MLX primitive");
    *handle = new Inner(std::move(p));
  });
}
void nxrt_mlx_capture_free(void *p) { delete static_cast<Inner *>(p); }
int nxrt_mlx_delegate(void *ctx, void *p, NxrtMlxError *error) {
  return guard(error, [&] {
    (*static_cast<Inner *>(p))->eval_gpu(eval(ctx).inputs, eval(ctx).outputs);
  });
}
int nxrt_mlx_allocate(mlx_array output, NxrtMlxError *error) {
  return guard(error, [&] {
    auto &a = unwrap(output);
    a.set_data(mx::allocator::malloc(a.nbytes()));
  });
}
int nxrt_mlx_share(mlx_array dst, mlx_array src, NxrtMlxError *error) {
  return guard(error, [&] { unwrap(dst).copy_shared_buffer(unwrap(src)); });
}
int nxrt_mlx_scratch(void *ctx, const int *dims, size_t rank, mlx_dtype type,
                     mlx_array *out, NxrtMlxError *error) {
  return guard(error, [&] {
    auto &a = eval(ctx).scratch.emplace_back(mx::Shape(dims, dims + rank),
                                             dtype(type), nullptr, Arrays{});
    a.set_data(mx::allocator::malloc(a.nbytes()));
    eval(ctx).encoder().add_temporary(a);
    out->ctx = &a;
  });
}
int nxrt_mlx_address(mlx_array a, uintptr_t *address, size_t *offset,
                     NxrtMlxError *error) {
  return guard(error, [&] {
    auto &array = unwrap(a);
    *address = reinterpret_cast<uintptr_t>(array.data<void>());
    *offset = array.offset();
  });
}
int nxrt_mlx_device_info(mlx_stream stream, char *name, size_t size,
                         bool *metal4, bool *available, NxrtMlxError *error) {
  return guard(error, [&] {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto &s = unwrap(stream);
    if (s.device.type != mx::Device::gpu)
      return;
    auto *dev = mx::metal::device(s.device).mtl_device();
    if (__builtin_available(macOS 26.2, *)) {
      *available = true;
      *metal4 = dev->supportsFamily(static_cast<MTL::GPUFamily>(5002));
      auto *arch = dev->architecture();
      if (arch && arch->name())
        std::snprintf(name, size, "%s", arch->name()->utf8String());
    }
  });
}
int nxrt_mlx_device_id(void *ctx, uintptr_t *out, NxrtMlxError *error) {
  return guard(error, [&] {
    *out = reinterpret_cast<uintptr_t>(eval(ctx).device().mtl_device());
  });
}
int nxrt_mlx_library(void *ctx, const uint8_t *bytes, size_t size, void **out,
                     NxrtMlxError *error) {
  return guard(error, [&] {
    auto data = dispatch_data_create(bytes, size, nullptr,
                                     DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NS::Error *err = nullptr;
    *out = eval(ctx).device().mtl_device()->newLibrary(data, &err);
    dispatch_release(data);
    if (!*out)
      throw std::runtime_error(err ? err->localizedDescription()->utf8String()
                                   : "Metal library load failed");
  });
}
void nxrt_mlx_library_free(void *p) {
  static_cast<MTL::Library *>(p)->release();
}
int nxrt_mlx_barrier(void *ctx, NxrtMlxError *error) {
  return guard(error, [&] { eval(ctx).encoder().barrier(); });
}
int nxrt_mlx_dispatch(void *ctx, void *lib, const char *name,
                      const NxrtMlxBinding *args, size_t count,
                      const size_t *groups, const size_t *threads,
                      NxrtMlxError *error) {
  return guard(error, [&] {
    auto *kernel =
        eval(ctx).device().get_kernel(name, static_cast<MTL::Library *>(lib));
    if (!kernel)
      throw std::runtime_error(std::string("missing Metal kernel ") + name);
    auto &encoder = eval(ctx).encoder();
    encoder.set_compute_pipeline_state(kernel);
    for (size_t i = 0; i < count; ++i) {
      auto &arg = args[i];
      if (arg.bytes)
        encoder.set_bytes(static_cast<const uint8_t *>(arg.bytes), arg.size, i);
      else if (arg.write)
        encoder.set_output_array(unwrap(arg.array), i);
      else
        encoder.set_input_array(unwrap(arg.array), i);
    }
    encoder.dispatch_threadgroups({groups[0], groups[1], groups[2]},
                                  {threads[0], threads[1], threads[2]});
  });
}
