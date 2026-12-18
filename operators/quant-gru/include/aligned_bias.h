#pragma once

#include "quantize_param_types.h"

namespace dev {
template <typename T>
void quantizeAlignedBias(const float* ih, const float* hh, T* ih_codes, T* hh_codes,
                         uint8_t* ih_mask, uint8_t* hh_mask, const GRUQuantParams& params);
}
