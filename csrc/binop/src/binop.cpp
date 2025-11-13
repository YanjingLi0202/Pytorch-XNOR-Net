#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "matmul.h"
#include "binop.h"

namespace {

inline uint32_t encode_val(const float* array, int n) {
    uint32_t r = 0;
    for (int i = 0; i < ENCODE_BIT && i < n; ++i) {
        if (array[i] > 0) {
            r |= (static_cast<uint32_t>(1) << i);
        }
    }
    return r;
}

void encode_rows_cpu_kernel(const float *columns, uint32_t *columns_binary, int m, int n) {
    const int blocks = 1 + (n - 1) / ENCODE_BIT;
    for (int i = 0; i < m * blocks; ++i) {
        const int row = i / blocks;
        const int offset = ENCODE_BIT * (i % blocks);
        columns_binary[i] = encode_val(columns + row * n + offset, n - offset);
    }
}

void encode_cols_cpu_kernel(const float *columns, uint32_t *columns_binary, int m, int n) {
    const int col_bin_m = 1 + (m - 1) / ENCODE_BIT;
    for (int i = 0; i < col_bin_m; ++i) {
        const int row_offset = i * ENCODE_BIT;
        if (row_offset >= m) {
            break;
        }
        for (int j = 0; j < n; ++j) {
            uint32_t value = 0;
            for (int k = 0; k < ENCODE_BIT && (row_offset + k) < m; ++k) {
                const int idx = j + n * (row_offset + k);
                if (columns[idx] > 0) {
                    value |= (static_cast<uint32_t>(1) << k);
                }
            }
            columns_binary[j + n * i] = value;
        }
    }
}

void unfolded_copy(torch::Tensor columns,
                   torch::Tensor input,
                   int kW, int kH,
                   int dW, int dH,
                   int padW, int padH,
                   int nInputPlane,
                   int inputWidth, int inputHeight,
                   int outputWidth, int outputHeight) {
    TORCH_CHECK(columns.is_contiguous(), "columns tensor must be contiguous");
    TORCH_CHECK(input.is_contiguous(), "input tensor must be contiguous");

    float *columns_data = columns.data_ptr<float>();
    const float *input_data = input.data_ptr<float>();

    const int64_t kernel_size = static_cast<int64_t>(kH) * kW;
    const int64_t input_plane_size = static_cast<int64_t>(inputHeight) * inputWidth;
    const int64_t output_plane_size = static_cast<int64_t>(outputHeight) * outputWidth;

    for (int64_t k = 0; k < static_cast<int64_t>(nInputPlane) * kernel_size; ++k) {
        const int64_t nip = k / kernel_size;
        const int64_t rest = k % kernel_size;
        const int64_t kh = rest / kW;
        const int64_t kw = rest % kW;
        float *dst = columns_data + nip * kernel_size * output_plane_size +
                      kh * kW * output_plane_size + kw * output_plane_size;
        const float *src = input_data + nip * input_plane_size;

        if (padW > 0 || padH > 0) {
            for (int64_t y = 0; y < outputHeight; ++y) {
                const int64_t iy = y * dH - padH + kh;
                float *dst_row = dst + y * outputWidth;
                if (iy < 0 || iy >= inputHeight) {
                    std::memset(dst_row, 0, sizeof(float) * outputWidth);
                    continue;
                }

                if (dW == 1) {
                    const int64_t ix = -padW + kw;
                    const int64_t lpad = std::max<int64_t>(0, padW - kw);
                    const int64_t rpad = std::max<int64_t>(0, padW - (kW - kw - 1));
                    if (outputWidth - rpad - lpad <= 0) {
                        std::memset(dst_row, 0, sizeof(float) * outputWidth);
                        continue;
                    }
                    if (lpad > 0) {
                        std::memset(dst_row, 0, sizeof(float) * lpad);
                    }
                    const float *src_ptr = src + iy * inputWidth + ix + lpad;
                    std::memcpy(dst_row + lpad, src_ptr, sizeof(float) * (outputWidth - rpad - lpad));
                    if (rpad > 0) {
                        std::memset(dst_row + outputWidth - rpad, 0, sizeof(float) * rpad);
                    }
                } else {
                    for (int64_t x = 0; x < outputWidth; ++x) {
                        const int64_t ix = x * dW - padW + kw;
                        float *dst_elem = dst_row + x;
                        if (ix < 0 || ix >= inputWidth) {
                            *dst_elem = 0.0f;
                        } else {
                            *dst_elem = src[iy * inputWidth + ix];
                        }
                    }
                }
            }
        } else {
            for (int64_t y = 0; y < outputHeight; ++y) {
                const int64_t iy = y * dH + kh;
                float *dst_row = dst + y * outputWidth;
                if (dW == 1) {
                    const float *src_row = src + iy * inputWidth + kw;
                    std::memcpy(dst_row, src_row, sizeof(float) * outputWidth);
                } else {
                    for (int64_t x = 0; x < outputWidth; ++x) {
                        dst_row[x] = src[iy * inputWidth + kw + x * dW];
                    }
                }
            }
        }
    }
}

void bin_spatial_convolutionmm_update_output_frame(
        torch::Tensor output,
        torch::Tensor weight,
        torch::Tensor bias,
        torch::Tensor ones,
        torch::Tensor bin_col,
        torch::Tensor alphas,
        int kW, int kH,
        int dW, int dH,
        int padW, int padH,
        int64_t nInputPlane,
        int64_t inputWidth, int64_t inputHeight,
        int64_t nOutputPlane,
        int64_t outputWidth, int64_t outputHeight) {
    auto output2d = output.view({nOutputPlane, outputHeight * outputWidth});
    output2d.zero_();
    binary_gemm_cpu(weight, bin_col, output2d, static_cast<int>(nOutputPlane),
                    kW * kH * static_cast<int>(nInputPlane), static_cast<int>(outputHeight * outputWidth),
                    0, 1, 1, alphas);
    if (bias.defined() && bias.numel() > 0) {
        auto bias_reshaped = bias.view({bias.size(0), 1});
        output2d.addmm_(bias_reshaped, ones);
    }
}

}  // namespace

void encode_rows_cpu(torch::Tensor input, torch::Tensor output) {
    TORCH_CHECK(input.device().is_cpu(), "encode_rows_cpu expects CPU input");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "encode_rows_cpu expects float input");
    TORCH_CHECK(input.dim() == 2, "encode_rows_cpu expects 2D input");
    auto in_contig = input.contiguous();
    const int m = static_cast<int>(in_contig.size(0));
    const int n = static_cast<int>(in_contig.size(1));
    const int blocks = 1 + (n - 1) / ENCODE_BIT;

    TORCH_CHECK(output.device().is_cpu(), "encode_rows_cpu expects CPU output tensor");
    TORCH_CHECK(output.dtype() == torch::kInt32, "encode_rows_cpu expects int32 output tensor");
    output.resize_({m, blocks});

    auto out_ptr = reinterpret_cast<uint32_t*>(output.data_ptr<int32_t>());
    encode_rows_cpu_kernel(in_contig.data_ptr<float>(), out_ptr, m, n);
}

void encode_cols_cpu(torch::Tensor input, torch::Tensor output) {
    TORCH_CHECK(input.device().is_cpu(), "encode_cols_cpu expects CPU input");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "encode_cols_cpu expects float input");
    TORCH_CHECK(input.dim() == 2, "encode_cols_cpu expects 2D input");
    auto in_contig = input.contiguous();
    const int m = static_cast<int>(in_contig.size(0));
    const int n = static_cast<int>(in_contig.size(1));
    const int blocks = 1 + (m - 1) / ENCODE_BIT;

    TORCH_CHECK(output.device().is_cpu(), "encode_cols_cpu expects CPU output tensor");
    TORCH_CHECK(output.dtype() == torch::kInt32, "encode_cols_cpu expects int32 output tensor");
    output.resize_({blocks, n});

    auto out_ptr = reinterpret_cast<uint32_t*>(output.data_ptr<int32_t>());
    encode_cols_cpu_kernel(in_contig.data_ptr<float>(), out_ptr, m, n);
}

void binary_gemm_cpu(torch::Tensor a, torch::Tensor b, torch::Tensor c,
                     int m, int nn, int k, int transb, int beta, int alpha, torch::Tensor alphas) {
    TORCH_CHECK(a.device().is_cpu(), "binary_gemm_cpu expects CPU tensors");
    TORCH_CHECK(b.device().is_cpu(), "binary_gemm_cpu expects CPU tensors");
    TORCH_CHECK(c.device().is_cpu(), "binary_gemm_cpu expects CPU tensors");
    TORCH_CHECK(alphas.device().is_cpu(), "binary_gemm_cpu expects CPU alphas");
    TORCH_CHECK(a.dtype() == torch::kInt32, "binary_gemm_cpu expects int32 encoded tensor a");
    TORCH_CHECK(b.dtype() == torch::kInt32, "binary_gemm_cpu expects int32 encoded tensor b");
    TORCH_CHECK(c.dtype() == torch::kFloat32, "binary_gemm_cpu expects float tensor c");
    TORCH_CHECK(alphas.dtype() == torch::kFloat32, "binary_gemm_cpu expects float alphas");

    auto a_contig = a.contiguous();
    auto b_contig = b.contiguous();
    auto alphas_flat = alphas.view({-1}).contiguous();

    if (c.dim() != 2 || c.size(0) * c.size(1) < m * k) {
        c.resize_({m, k});
    }
    TORCH_CHECK(c.is_contiguous(), "binary_gemm_cpu expects contiguous output tensor");

    auto A = reinterpret_cast<uint32_t*>(a_contig.data_ptr<int32_t>());
    auto B = reinterpret_cast<uint32_t*>(b_contig.data_ptr<int32_t>());
    auto C = c.data_ptr<float>();
    auto D = alphas_flat.data_ptr<float>();

    const int n = 1 + (nn - 1) / ENCODE_BIT;
    const int brow = transb ? 1 : k;
    const int bcol = transb ? n : 1;
    dgemm_nn(m, k, nn, A, n, 1, B, brow, bcol, C, k, 1, beta, alpha, D);
}

void THNN_Bin_SpatialConvolutionMM_updateOutput(
        torch::Tensor input,
        torch::Tensor output,
        torch::Tensor weight,
        torch::Tensor bias,
        torch::Tensor columns,
        torch::Tensor alphas,
        int kH, int kW,
        int dH, int dW,
        int padH, int padW) {
    TORCH_CHECK(input.device().is_cpu(), "convolution expects CPU input");
    TORCH_CHECK(weight.device().is_cpu(), "convolution expects CPU weight");
    TORCH_CHECK(bias.device().is_cpu(), "convolution expects CPU bias");
    TORCH_CHECK(columns.device().is_cpu(), "convolution expects CPU columns");
    TORCH_CHECK(alphas.device().is_cpu(), "convolution expects CPU alphas");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "convolution expects float input");
    TORCH_CHECK(weight.dtype() == torch::kInt32, "convolution expects int32 weight");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "convolution expects float bias");
    TORCH_CHECK(columns.dtype() == torch::kFloat32, "convolution expects float columns");
    TORCH_CHECK(alphas.dtype() == torch::kFloat32, "convolution expects float alphas");

    auto input_contig = input.contiguous();
    bool squeezed_batch = false;
    if (input_contig.dim() == 3) {
        input_contig = input_contig.unsqueeze(0);
        squeezed_batch = true;
    }
    TORCH_CHECK(input_contig.dim() == 4, "convolution expects 3D or 4D input");

    const int64_t batchSize = input_contig.size(0);
    const int64_t nInputPlane = input_contig.size(1);
    const int64_t inputHeight = input_contig.size(2);
    const int64_t inputWidth = input_contig.size(3);

    TORCH_CHECK(weight.dim() == 2, "weight must be 2D encoded tensor");
    const int64_t nOutputPlane = weight.size(0);

    const int64_t outputHeight = (inputHeight + 2 * padH - kH) / dH + 1;
    const int64_t outputWidth = (inputWidth + 2 * padW - kW) / dW + 1;
    TORCH_CHECK(outputHeight > 0 && outputWidth > 0, "calculated output size is invalid");

    auto float_options = input.options();
    auto ones = torch::ones({1, outputHeight * outputWidth}, float_options);

    output.resize_({batchSize, nOutputPlane, outputHeight, outputWidth});
    TORCH_CHECK(output.dtype() == torch::kFloat32, "output tensor must have dtype float32");
    columns.resize_({batchSize, kW * kH * nInputPlane, outputHeight * outputWidth});

    auto bin_col = torch::empty({batchSize, weight.size(0), outputHeight * outputWidth}, weight.options());
    auto alphas_flat = alphas.view({-1}).contiguous();

    for (int64_t t = 0; t < batchSize; ++t) {
        auto input_t = input_contig[t].contiguous();
        auto columns_t = columns[t];
        TORCH_CHECK(columns_t.is_contiguous(), "columns slices must be contiguous after resize");
        auto bin_col_t = bin_col[t];

        unfolded_copy(columns_t, input_t, kW, kH, dW, dH, padW, padH,
                      static_cast<int>(nInputPlane), static_cast<int>(inputWidth), static_cast<int>(inputHeight),
                      static_cast<int>(outputWidth), static_cast<int>(outputHeight));
        encode_cols_cpu(columns_t, bin_col_t);
    }

    for (int64_t t = 0; t < batchSize; ++t) {
        auto output_t = output[t];
        auto bin_col_t = bin_col[t];
        bin_spatial_convolutionmm_update_output_frame(
            output_t, weight, bias, ones, bin_col_t, alphas_flat,
            kW, kH, dW, dH, padW, padH,
            nInputPlane, inputWidth, inputHeight, nOutputPlane, outputWidth, outputHeight);
    }

    if (squeezed_batch) {
        output.resize_({nOutputPlane, outputHeight, outputWidth});
        columns.resize_({kW * kH * nInputPlane, outputHeight * outputWidth});
    }
}
