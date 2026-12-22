#pragma once

#include <torch/extension.h>

namespace rx_mixed {
using Tensors = std::vector<at::Tensor>;

Tensors forward(const at::Tensor& x, const at::Tensor& h, const at::Tensor& c,
                const at::Tensor& wi, const at::Tensor& wh, const at::Tensor& bi,
                const at::Tensor& bh, const at::Tensor& grids, const at::Tensor& channels,
                bool training);
Tensors backward(const Tensors& saved, const at::Tensor& dy, const at::Tensor& dh,
                 const at::Tensor& dc);

inline void bind(pybind11::module_& module) {
    module.def("forward_mixed", &forward);
    module.def("backward_mixed", &backward);
}
}  // namespace rx_mixed
