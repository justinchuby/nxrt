#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void probe(const device half *a [[buffer(0)]],
                  const device int8_t *b [[buffer(1)]],
                  device float *c [[buffer(2)]]) {
  constexpr auto desc = matmul2d_descriptor(48, 128, 256, false, true, false);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto ta = tensor<device half, dextents<int, 2>, tensor_inline>(
      const_cast<device half *>(a), dextents<int, 2>(256, 48),
      array<int, 2>{1, 256});
  auto tb = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
      const_cast<device int8_t *>(b), dextents<int, 2>(256, 128),
      array<int, 2>{1, 1024});
  auto tc = tensor<device float, dextents<int, 2>, tensor_inline>(
      c, dextents<int, 2>(128, 48), array<int, 2>{1, 128});
  auto out =
      op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb),
                                                     float>();
  op.run(ta, tb, out);
  out.store(tc);
}
