#pragma once

namespace kernel {
// FP32 carries codes. Bias must be rounded in the accumulator domain first.
__device__ __forceinline__ float linearCode(float dot, float correction, float bias,
                                            float bias_ratio, float output_ratio, float zp) {
    const float centered = dot - correction;
    return rintf((centered + rintf(bias * bias_ratio)) * output_ratio) + zp;
}
}  // namespace kernel
