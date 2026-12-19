template <typename Scalar>
__device__ Scalar nxrt_ml_input(const void* input, unsigned long long index, unsigned int dtype) {
  switch (dtype) {
    case 1: return (Scalar)((const float*)input)[index];
    case 11: return (Scalar)((const double*)input)[index];
    case 7: return (Scalar)((const long long*)input)[index];
    default: return (Scalar)((const int*)input)[index];
  }
}

template <typename Scalar>
__device__ Scalar nxrt_svm_response(
    const void* input, const float* support, unsigned long long origin,
    unsigned long long features, unsigned int dtype, unsigned int kind, const float* parameters) {
  Scalar sum = (Scalar)0;
  if (kind == 2u) { // RBF uses squared distances, not dot products.
    for (unsigned long long i = 0; i < features; ++i) {
      const Scalar delta = nxrt_ml_input<Scalar>(input, origin + i, dtype) - (Scalar)support[i];
      sum += delta * delta;
    }
    return (Scalar)exp((double)(-(Scalar)parameters[0] * sum));
  }
  for (unsigned long long i = 0; i < features; ++i) {
    sum += nxrt_ml_input<Scalar>(input, origin + i, dtype) * (Scalar)support[i];
  }
  if (kind == 0u) return sum;
  const Scalar base = (Scalar)parameters[0] * sum + (Scalar)parameters[1];
  if (kind == 1u) return (Scalar)pow((double)base, (double)parameters[2]);
  return (Scalar)tanh((double)base);
}

template <typename Scalar>
__device__ double nxrt_svm_margin(
    const void* input, const float* weights, unsigned long long row,
    unsigned long long features, unsigned long long supports, unsigned int dtype,
    unsigned int kind) {
  // The immutable table is [support coefficients, rho, gamma/coef0/degree, vectors].
  const float* parameters = weights + supports + 1;
  const float* vectors = parameters + 3;
  const auto origin = row * features;
  Scalar sum = (Scalar)0;
  for (unsigned long long index = 0; index < supports; ++index) {
    const Scalar value = nxrt_svm_response<Scalar>(
        input, vectors + index * features, origin, features, dtype, kind, parameters);
    sum += (Scalar)weights[index] * value;
  }
  return (double)(sum + (Scalar)weights[supports]);
}
