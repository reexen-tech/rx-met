// Shared time-major kernels for one direction. The package supplies the
// carrier-specific Linear epilogue. No per-step host reads or allocations.
#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace rx_mixed {
using at::Tensor;
using Tensors = std::vector<Tensor>;

namespace {
constexpr int Gates = is_lstm ? 4 : 3;
constexpr int Threads = 128;
constexpr int Saved = is_lstm ? 10 : 7;
enum Point { Input, Feedback, Ih, Hh, Cell, CellTanh, GateIn = 6, GateOut = 10, Output = 14 };
struct Grid {
    float scale, zero, low, high;

    __device__ float clamp(float raw, int& bits, int bit) const {
        if (raw < low || raw > high) bits |= 1 << bit;
        return fminf(high, fmaxf(low, raw));
    }

    __device__ float code(float x, int& bits, int bit, bool master = false) const {
        const float rounded = is_lstm && master
            ? static_cast<float>(rint(static_cast<double>(x) / scale)) : rintf(x / scale);
        return clamp(rounded + zero, bits, bit);
    }

    __device__ float real(float q) const { return (q - zero) * scale; }

    __device__ float optional(float x, int& bits, int bit) const {
        return scale ? real(code(x, bits, bit)) : x;
    }
};
struct Channel {
    Grid weight, bias;
    Ratio bias_to_acc, acc_to_out;
};
struct Projection {
    float correction, bias;
    Ratio bias_to_acc, acc_to_out;
};
static_assert(sizeof(Grid) == 4 * sizeof(float) && sizeof(Channel) == 12 * sizeof(float));

__device__ float keep(int bits, int i) { return (bits & (1 << i)) ? 0.f : 1.f; }

template<bool Train>
__global__ void prepareWeights(int count, int cols, const Grid* grids, int input_point,
                               const Channel* params, const float* w, const float* b,
                               float* wq, Projection* rows, float* wd, uint8_t* wm, uint8_t* bm) {
    // One warp per row. Recompute codes after optimizer updates.
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= count) return;
    const Channel ch = params[row];
    float sum = 0.f;
    for (int col = threadIdx.x; col < cols; col += 32) {
        const int i = row * cols + col;
        int bits = 0;
        const float q = ch.weight.code(w[i], bits, 0, true);
        wq[i] = q;
        sum += q;
        if (Train) {
            wd[i] = ch.weight.real(q);
            wm[i] = keep(bits, 0);
        }
    }
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!threadIdx.x) {
        int bits = 0;
        const float bias = b ? ch.bias.code(b[row], bits, 0, true) - ch.bias.zero : 0.f;
        rows[row] = {sum * grids[input_point].zero, bias, ch.bias_to_acc, ch.acc_to_out};
        if (Train) bm[row] = keep(bits, 0);
    }
}

template<bool Train>
__global__ void prepareInput(int n, const Grid* grids, const float* x, float* q,
                             float* xd, uint8_t* mask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int bits = 0;
    q[i] = grids[Input].code(x[i], bits, 0, true);
    if (Train) {
        xd[i] = grids[Input].real(q[i]);
        mask[i] = keep(bits, 0);
    }
}

// One bit per saturated boundary. A disabled boundary never sets its bit.
constexpr int IhClip = 15, HhClip = 19;
template<bool Train>
__device__ void storeHidden(const Grid* grids, int i, float value, int bits,
                            float* h, float* codes, float* hd, int* masks, bool initial = false) {
    const bool shared = grids[Output].scale != 0.f;
    const Grid grid = grids[Feedback];
    const float q = grid.code(value, bits, shared ? Output : Feedback, initial);
    *codes = q;
    h[i] = shared ? grid.real(q) : value;
    if (Train) {
        hd[i] = grid.real(q);
        masks[i] = bits;
    }
}

template<bool Train>
__global__ void initial(int n, const Grid* grids, const float* h0, const float* c0,
                        float* h, float* c, float* codes, float* hd, int* masks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int bits = 0;
    if (is_lstm) {
        const Grid cell = grids[Cell];
        c[i] = cell.scale ? cell.real(cell.code(c0[i], bits, Cell, true)) : c0[i];
    }
    storeHidden<Train>(grids, i, h0[i], bits, h, codes + i, hd, masks, true);
}

__device__ float project(float dot, Projection p, Grid grid, int& bits, int bit) {
    const float raw = linearCode(dot, p.correction, p.bias, p.bias_to_acc,
                                 p.acc_to_out, grid.zero);
    return grid.real(grid.clamp(raw, bits, bit));
}

template<bool Train>
__global__ void step(int t, int n, int hidden, const Grid* grids, const Projection* rows,
                     const float* a, const float* b, float* h, float* c, float* codes,
                     float* hd, float* cache, int* masks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int old = t * n + i, next = old + n;
    const int j = i % hidden, base = (i / hidden) * Gates * hidden + j;
    int bits = 0;
    float gate[Gates];
    #pragma unroll
    for (int k = 0; k < Gates; ++k) {
        const int ch = k * hidden + j, idx = base + k * hidden;
        const float x = project(a[idx], rows[ch], grids[Ih], bits, IhClip + k);
        const float y = project(b[idx], rows[Gates * hidden + ch], grids[Hh], bits, HhClip + k);
        const bool candidate = k == 2;
        const float v = candidate && !is_lstm ? x + gate[0] * y : x + y;
        const float u = grids[GateIn + k].optional(v, bits, GateIn + k);
        const float real = candidate ? tanhf(u) : 1.f / (1.f + expf(-u));
        gate[k] = grids[GateOut + k].optional(real, bits, GateOut + k);
        if (Train) {
            cache[k * n + i] = real;
            cache[(Gates + k) * n + i] = gate[k];
            if (!is_lstm && candidate) cache[6 * n + i] = y;
        }
    }
    float value;
    if (is_lstm) {
        const float cell = grids[Cell].optional(
            gate[1] * c[Train ? old : i] + gate[0] * gate[2], bits, Cell);
        c[Train ? next : i] = cell;
        const float real = tanhf(cell);
        const float effective = grids[CellTanh].optional(real, bits, CellTanh);
        value = gate[3] * effective;
        if (Train) {
            cache[8 * n + i] = real;
            cache[9 * n + i] = effective;
        }
    } else {
        value = gate[1] * h[old] + (1.f - gate[1]) * gate[2];
    }
    // Only one step of codes survives. State and gradient tapes are time-major.
    storeHidden<Train>(grids, next, value, bits, h, codes + i, hd, masks);
}

__device__ float gateDerivative(float real, int k, int bits) {
    const float slope = k == 2 ? 1.f - real * real : real * (1.f - real);
    return slope * keep(bits, GateIn + k) * keep(bits, GateOut + k);
}

__global__ void reverseStep(int n, int hidden, const float* dy, float* direct, const float* via,
                            float* dc, const float* h, const float* c, const float* cache,
                            const int* masks, float* da, float* db) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int bits = masks[i];
    const float dh = (dy[i] + direct[i] + via[i] * keep(bits, Feedback)) * keep(bits, Output);
    float d[Gates], gate[Gates], slope[Gates];
    #pragma unroll
    for (int k = 0; k < Gates; ++k) {
        gate[k] = cache[(Gates + k) * n + i];
        slope[k] = gateDerivative(cache[k * n + i], k, bits);
    }
    if (is_lstm) {
        const float th = cache[8 * n + i];
        const float grad = (dc[i] + dh * gate[3] * keep(bits, CellTanh) * (1.f - th * th))
                           * keep(bits, Cell);
        d[0] = grad * gate[2] * slope[0];
        d[1] = grad * c[i] * slope[1];
        d[2] = grad * gate[0] * slope[2];
        d[3] = dh * cache[9 * n + i] * slope[3];
        dc[i] = grad * gate[1];
        direct[i] = 0.f;
    } else {
        d[2] = dh * (1.f - gate[1]) * slope[2];
        d[1] = dh * (h[i] - gate[2]) * slope[1];
        d[0] = d[2] * cache[6 * n + i] * slope[0];
        direct[i] = dh * gate[1];
    }
    const int base = (i / hidden) * Gates * hidden + i % hidden;
    #pragma unroll
    for (int k = 0; k < Gates; ++k) {
        da[base + k * hidden] = d[k] * keep(bits, IhClip + k);
        const float r = !is_lstm && k == 2 ? d[k] * gate[0] : d[k];
        db[base + k * hidden] = r * keep(bits, HhClip + k);
    }
}

__global__ void initialGrad(int n, float* dh, const float* via, float* dc, const int* masks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int bits = masks[i];
    dh[i] = (dh[i] + via[i] * keep(bits, Feedback)) * keep(bits, Output);
    if (is_lstm) dc[i] *= keep(bits, Cell);
}

int blocks(int n) { return 1 + (n - 1) / Threads; }

// Small recurrent grids would otherwise occupy just a handful of SMs.
int stepThreads(int n) { return n <= 4096 ? 32 : Threads; }

void check(const Tensor& x, at::Device device, at::IntArrayRef shape,
           at::ScalarType type = at::kFloat) {
    TORCH_CHECK(x.device() == device && x.is_contiguous() && x.scalar_type() == type &&
                x.sizes() == shape && x.numel() <= INT_MAX, "Invalid mixed recurrent tensor: ",
                x.sizes(), " expected ", shape);
}

template<bool Train>
Tensors run(const Tensor& x, const Tensor& h0, const Tensor& c0,
            const Tensor& wi, const Tensor& wh, const Tensor& bi, const Tensor& bh,
            const Tensor& grids, const Tensor& channels) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int T = x.size(0), B = x.size(1), I = x.size(2), H = h0.size(1);
    const int n = H * B, rows = Gates * H;
    auto options = x.options();
    auto empty = at::empty({0}, options);
    auto xq = at::empty_like(x), wq = at::empty_like(wi), rq = at::empty_like(wh);
    auto xd = Train ? at::empty_like(x) : empty;
    auto wd = Train ? at::empty_like(wi) : empty;
    auto rd = Train ? at::empty_like(wh) : empty;
    const auto mask_options = options.dtype(at::kByte);
    auto xm = Train ? at::empty(x.sizes(), mask_options) : empty;
    auto wm = Train ? at::empty(wi.sizes(), mask_options) : empty;
    auto rm = Train ? at::empty(wh.sizes(), mask_options) : empty;
    auto bm = Train ? at::empty({2, rows}, mask_options) : empty;
    auto projection = at::empty({2 * rows, int(sizeof(Projection) / sizeof(float))}, options);
    auto* params = reinterpret_cast<const Channel*>(channels.data_ptr<float>());
    auto* packed = reinterpret_cast<Projection*>(projection.data_ptr<float>());
    auto* grid = reinterpret_cast<const Grid*>(grids.data_ptr<float>());
    prepareInput<Train><<<blocks(x.numel()), Threads, 0, stream>>>(
        x.numel(), grid, x.data_ptr<float>(), xq.data_ptr<float>(), xd.data_ptr<float>(),
        Train ? xm.data_ptr<uint8_t>() : nullptr);
    auto weights = [&](int side, int cols, const Tensor& weight, const Tensor& bias,
                       Tensor& q, Tensor& d, Tensor& mask) {
        prepareWeights<Train><<<(rows + 3) / 4, dim3(32, 4), 0, stream>>>(
            rows, cols, grid, side, params + side * rows, weight.data_ptr<float>(),
            bias.numel() ? bias.data_ptr<float>() : nullptr, q.data_ptr<float>(),
            packed + side * rows, d.data_ptr<float>(), Train ? mask.data_ptr<uint8_t>() : nullptr,
            Train ? bm.data_ptr<uint8_t>() + side * rows : nullptr);
    };
    weights(Input, I, wi, bi, wq, wd, wm);
    weights(Feedback, H, wh, bh, rq, rd, rm);

    auto h = at::empty({T+1, B, H}, options);
    auto c = is_lstm ? at::empty({Train ? T+1 : 1, B, H}, options) : empty;
    auto hd = Train ? at::empty_like(h) : empty;
    auto masks = at::empty({Train ? (T+1)*n : 0}, options.dtype(at::kInt));
    auto cache = Train ? at::empty({T, Saved, n}, options) : empty;
    auto codes = at::empty({B, H}, options);
    initial<Train><<<blocks(n), Threads, 0, stream>>>(
        n, grid, h0.data_ptr<float>(), c0.data_ptr<float>(), h.data_ptr<float>(),
        c.data_ptr<float>(), codes.data_ptr<float>(), hd.data_ptr<float>(), masks.data_ptr<int>());

    auto a = at::mm(xq.view({T*B, I}), wq.t());
    // Match each package's recurrent GEMM layout. For GRU amortize the
    // column-major conversion over the sequence, never over individual steps.
    if (!is_lstm && T > 1) rq = rq.t().contiguous();
    const auto op = !is_lstm && T > 1 ? CUBLAS_OP_N : CUBLAS_OP_T;
    const int leading = op == CUBLAS_OP_N ? rows : H;
    const auto handle = at::cuda::getCurrentCUDABlasHandle();
    const float one = 1.f, zero = 0.f;
    auto b = at::empty({B, rows}, options);
    const int threads = stepThreads(n);
    for (int t = 0; t < T; ++t) {
        TORCH_CUDABLAS_CHECK(cublasSgemm(handle, op, CUBLAS_OP_N, rows, B, H,
            &one, rq.data_ptr<float>(), leading, codes.data_ptr<float>(), H, &zero,
            b.data_ptr<float>(), rows));
        step<Train><<<1 + (n-1)/threads, threads, 0, stream>>>(
            t, n, H, grid, packed, a.data_ptr<float>() + t * B * rows, b.data_ptr<float>(),
            h.data_ptr<float>(), c.data_ptr<float>(), codes.data_ptr<float>(), hd.data_ptr<float>(),
            Train ? cache.data_ptr<float>() + t * Saved * n : nullptr, masks.data_ptr<int>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!Train) return {h, c};
    return {h, c, xd, hd, wd, rd, xm, wm, rm, bm, masks, cache};
}
}  // namespace

Tensors forward(const Tensor& x, const Tensor& h, const Tensor& c,
                const Tensor& wi, const Tensor& wh, const Tensor& bi, const Tensor& bh,
                const Tensor& grids, const Tensor& channels, bool training) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && h.dim() == 2 && x.numel() && h.numel(),
                "Mixed forward requires CUDA [T,B,I] input and [B,H] state");
    const auto dev = x.device();
    const c10::cuda::CUDAGuard guard(dev);
    at::NoTF32Guard math;
    const auto T = x.size(0), B = x.size(1), I = x.size(2), H = h.size(1), rows = Gates * H;
    check(x, dev, {T,B,I});
    check(h, dev, {B,H});
    if (is_lstm) check(c, dev, {B,H});
    else check(c, dev, {0});
    check(wi, dev, {rows,I});
    check(wh, dev, {rows,H});
    check(bi, dev, {bi.numel() ? rows : 0});
    check(bh, dev, bi.sizes());
    check(grids, dev, {15,4});
    check(channels, dev, {2,rows,12});
    TORCH_CHECK(T * B <= INT_MAX / Saved / H, "Mixed recurrent sequence too large");
    return (training ? run<true> : run<false>)(x,h,c,wi,wh,bi,bh,grids,channels);
}

Tensors backward(const Tensors& saved, const Tensor& dy, const Tensor& dh, const Tensor& dc) {
    TORCH_CHECK(saved.size() == 12 && dy.is_cuda() && dy.dim() == 3 && dy.numel(),
                "Mixed backward requires forward checkpoints and [T,B,H] gradient");
    const auto dev = dy.device();
    const c10::cuda::CUDAGuard guard(dev);
    at::NoTF32Guard math;
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto& h = saved[0];
    const auto& c = saved[1];
    const auto& x = saved[2];
    const auto& hd = saved[3];
    const auto& w = saved[4];
    const auto& r = saved[5];
    const auto& masks = saved[10];
    const auto& cache = saved[11];
    check(dy, dev, dy.sizes());
    TORCH_CHECK(dy.numel() <= INT_MAX / Saved && x.dim() == 3 && x.numel());
    const int T = dy.size(0), B = dy.size(1), H = dy.size(2), n = B * H, rows = Gates * H;
    check(x, dev, {T,B,x.size(2)});
    check(h, dev, {T+1,B,H});
    check(hd, dev, h.sizes());
    check(dh, dev, {B,H});
    if (is_lstm) {
        check(c, dev, h.sizes());
        check(dc, dev, dh.sizes());
    } else {
        check(c, dev, {0});
        check(dc, dev, {0});
    }
    check(w, dev, {rows,x.size(2)});
    check(r, dev, {rows,H});
    check(saved[6], dev, x.sizes(), at::kByte);
    check(saved[7], dev, w.sizes(), at::kByte);
    check(saved[8], dev, r.sizes(), at::kByte);
    check(saved[9], dev, {2,rows}, at::kByte);
    check(masks, dev, {(T+1)*n}, at::kInt);
    check(cache, dev, {T,Saved,n});
    auto direct = dh.clone(), cell = dc.clone(), via = at::zeros_like(dh);
    auto da = at::empty({T*B,rows}, dy.options()), db = at::empty_like(da);
    const auto handle = at::cuda::getCurrentCUDABlasHandle();
    const float one = 1.f, zero = 0.f;
    const int threads = stepThreads(n);
    for (int t = T-1; t >= 0; --t) {
        reverseStep<<<1 + (n-1)/threads, threads, 0, stream>>>(
            n, H, dy.data_ptr<float>() + t*n, direct.data_ptr<float>(), via.data_ptr<float>(),
            cell.data_ptr<float>(), h.data_ptr<float>() + t*n,
            is_lstm ? c.data_ptr<float>() + t*n : nullptr, cache.data_ptr<float>() + t*Saved*n,
            masks.data_ptr<int>() + (t+1)*n, da.data_ptr<float>() + t*B*rows,
            db.data_ptr<float>() + t*B*rows);
        TORCH_CUDABLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, H, B, rows,
            &one, r.data_ptr<float>(), H, db.data_ptr<float>() + t*B*rows, rows, &zero,
            via.data_ptr<float>(), H));
    }
    initialGrad<<<blocks(n), Threads, 0, stream>>>(
        n, direct.data_ptr<float>(), via.data_ptr<float>(), cell.data_ptr<float>(), masks.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto dx = at::mm(da,w).view_as(x).mul_(saved[6]);
    auto dw = at::mm(da.t(), x.view({T*B,-1})).mul_(saved[7]);
    auto dr = at::mm(db.t(), hd.narrow(0,0,T).view({T*B,H})).mul_(saved[8]);
    return {dx, direct, cell, dw, dr, da.sum(0).mul_(saved[9][0]), db.sum(0).mul_(saved[9][1])};
}
}  // namespace rx_mixed
