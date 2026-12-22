#include "linear_fp.cuh"

namespace rx_mixed {
constexpr bool is_lstm = false;
struct Ratio { float value, unused; };

__device__ float linearCode(float dot, float correction, float bias,
                            Ratio b, Ratio y, float zero) {
    return kernel::linearCode(dot, correction, bias, b.value, y.value, zero);
}
}  // namespace rx_mixed

#include "../../../common/mixed_cuda.cuh"
