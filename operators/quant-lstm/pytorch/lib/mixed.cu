#include "../../src/lstm/cuda/quantized_fp_math.cuh"

namespace rx_mixed {
constexpr bool is_lstm = true;
struct Ratio {
    float multiplier, shift;
    __device__ float apply(float value) const {
        return quant_lstm::cuda_detail::applyEncodedRescaleCore(
            value, multiplier != 0, static_cast<uint16_t>(multiplier), static_cast<int8_t>(shift));
    }
};

__device__ float linearCode(float dot, float correction, float bias,
                            Ratio b, Ratio y, float zero) {
    return y.apply((dot - correction) + b.apply(bias)) + zero;
}
}  // namespace rx_mixed

#include "../../../common/mixed_cuda.cuh"
