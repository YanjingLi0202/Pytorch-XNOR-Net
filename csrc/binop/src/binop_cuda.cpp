#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "binop_cuda_kernel.h"

namespace {

template <typename Tensor>
void check_cuda_float(const Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.dtype() == torch::kFloat32, name, " must have dtype float32");
}

template <typename Tensor>
void check_cuda_int(const Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.dtype() == torch::kInt32, name, " must have dtype int32");
}

}  // namespace

void binary_gemm(torch::Tensor weight, torch::Tensor columns_binary, torch::Tensor output_n,
                 int m, int nn, int k, int transb, int alpha, int beta, torch::Tensor alphas) {
    check_cuda_int(weight, "weight");
    check_cuda_int(columns_binary, "columns_binary");
    check_cuda_float(output_n, "output_n");
    check_cuda_float(alphas, "alphas");

    auto weight_contig = weight.contiguous();
    auto columns_contig = columns_binary.contiguous();
    auto alphas_flat = alphas.view({-1}).contiguous();

    if (output_n.dim() != 2 || output_n.size(0) * output_n.size(1) < m * k) {
        output_n.resize_({m, k});
    }
    TORCH_CHECK(output_n.is_contiguous(), "output tensor must be contiguous");

    auto stream = at::cuda::getCurrentCUDAStream();

    auto A = reinterpret_cast<uint32_t*>(weight_contig.data_ptr<int32_t>());
    auto B = reinterpret_cast<uint32_t*>(columns_contig.data_ptr<int32_t>());
    auto C = output_n.data_ptr<float>();
    float* D = alpha ? alphas_flat.data_ptr<float>() : nullptr;

    binary_gemm_cuda(A, B, C, m, nn, k, transb, alpha, beta, D, stream);
}

void im2col(torch::Tensor data_im, int channels,
            int height, int width,
            int ksize_h, int ksize_w, int pad_h,
            int pad_w, int stride_h, int stride_w,
            int dilation_h, int dilation_w, torch::Tensor data_col) {
    check_cuda_float(data_im, "data_im");
    check_cuda_float(data_col, "data_col");

    auto data_im_contig = data_im.contiguous();
    TORCH_CHECK(data_col.is_contiguous(), "data_col must be contiguous");

    const int height_col = (height + 2 * pad_h - (dilation_h * (ksize_h - 1) + 1)) / stride_h + 1;
    const int width_col  = (width + 2 * pad_w - (dilation_w * (ksize_w - 1) + 1)) / stride_w + 1;
    const int num_kernels = channels * height_col * width_col;

    auto stream = at::cuda::getCurrentCUDAStream();

    float* d_im = data_im_contig.data_ptr<float>();
    float* d_col = data_col.data_ptr<float>();

    im2col_cuda(num_kernels, d_im, height, width, ksize_h, ksize_w,
                pad_h, pad_w, stride_h, stride_w,
                dilation_h, dilation_w,
                height_col, width_col, d_col, stream);

    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "im2col kernel launch failed");
}

void encode_rows(torch::Tensor input, torch::Tensor output) {
    check_cuda_float(input, "input");
    check_cuda_int(output, "output");
    TORCH_CHECK(input.dim() == 2, "encode_rows expects 2D input");

    auto input_contig = input.contiguous();
    const int m = static_cast<int>(input_contig.size(0));
    const int n = static_cast<int>(input_contig.size(1));
    const int l = 1 + (n - 1) / ENCODE_BITS;

    output.resize_({m, l});
    TORCH_CHECK(output.is_contiguous(), "encode_rows output must be contiguous");

    auto stream = at::cuda::getCurrentCUDAStream();

    float* a = input_contig.data_ptr<float>();
    uint32_t* b = reinterpret_cast<uint32_t*>(output.data_ptr<int32_t>());

    encode_rows_cuda(a, b, m, n, l, stream);
}

void encode_cols(torch::Tensor input, torch::Tensor output) {
    check_cuda_float(input, "input");
    check_cuda_int(output, "output");
    TORCH_CHECK(input.dim() == 2, "encode_cols expects 2D input");

    auto input_contig = input.contiguous();
    const int n = static_cast<int>(input_contig.size(0));
    const int k = static_cast<int>(input_contig.size(1));
    const int l = 1 + (n - 1) / ENCODE_BITS;

    output.resize_({l, k});
    TORCH_CHECK(output.is_contiguous(), "encode_cols output must be contiguous");

    auto stream = at::cuda::getCurrentCUDAStream();

    float* a = input_contig.data_ptr<float>();
    uint32_t* b = reinterpret_cast<uint32_t*>(output.data_ptr<int32_t>());

    encode_cols_cuda(a, b, n, k, stream);
}

void BinarySpatialConvolution_updateOutput(
           torch::Tensor input,
           torch::Tensor output,
           torch::Tensor weight,
           torch::Tensor columns,
           torch::Tensor bias,
           torch::Tensor alphas,
           int nInputPlane,
           int kH, int kW,
           int sH, int sW,
           int padH, int padW) {
    check_cuda_float(input, "input");
    check_cuda_float(output, "output");
    check_cuda_int(weight, "weight");
    check_cuda_float(columns, "columns");
    check_cuda_float(bias, "bias");
    check_cuda_float(alphas, "alphas");

    auto input_contig = input.contiguous();
    bool squeezed_batch = false;
    if (input_contig.dim() == 3) {
        input_contig = input_contig.unsqueeze(0);
        squeezed_batch = true;
    }
    TORCH_CHECK(input_contig.dim() == 4, "BinarySpatialConvolution expects 3D or 4D input");

    const int64_t batchSize = input_contig.size(0);
    const int64_t inputHeight = input_contig.size(2);
    const int64_t inputWidth = input_contig.size(3);
    const int64_t nOutputPlane = weight.size(0);

    const int64_t outputHeight = (inputHeight + 2 * padH - kH) / sH + 1;
    const int64_t outputWidth  = (inputWidth + 2 * padW - kW) / sW + 1;
    TORCH_CHECK(outputHeight > 0 && outputWidth > 0, "Invalid output size calculated");

    output.resize_({batchSize, nOutputPlane, outputHeight, outputWidth});
    TORCH_CHECK(output.is_contiguous(), "output tensor must be contiguous");
    columns.resize_({nInputPlane * kH * kW, outputHeight * outputWidth});

    auto ones = torch::ones({1, outputHeight * outputWidth}, bias.options());
    auto columns_binary = torch::empty({weight.size(1), outputHeight * outputWidth}, weight.options());
    auto alphas_flat = alphas.view({-1}).contiguous();

    for (int64_t elt = 0; elt < batchSize; ++elt) {
        auto input_n = input_contig[elt].contiguous();
        auto output_n = output[elt];
        auto output_2d = output_n.view({nOutputPlane, outputHeight * outputWidth});
        output_2d.zero_();
        if (bias.numel() > 0) {
            auto bias_view = bias.view({nOutputPlane, 1});
            output_2d.addmm_(bias_view, ones);
        }

        im2col(input_n, nInputPlane, static_cast<int>(inputHeight), static_cast<int>(inputWidth),
               kH, kW, padH, padW, sH, sW, 1, 1, columns);
        encode_cols(columns, columns_binary);
        binary_gemm(weight, columns_binary, output_2d, static_cast<int>(nOutputPlane),
                    nInputPlane * kH * kW, static_cast<int>(outputHeight * outputWidth),
                    0, 1, 1, alphas_flat);
    }

    if (squeezed_batch) {
        output.resize_({nOutputPlane, outputHeight, outputWidth});
    }
}
