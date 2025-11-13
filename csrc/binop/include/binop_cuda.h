#pragma once

#include <torch/extension.h>

void binary_gemm(torch::Tensor weight, torch::Tensor columns_binary, torch::Tensor output_n, int m, int nn, int k, int transb, int alpha, int beta, torch::Tensor alphas);

void im2col(torch::Tensor data_im, int channels, int height, int width, int ksize_h, int ksize_w, int pad_h, int pad_w, int stride_h, int stride_w, int dilation_h, int dilation_w, torch::Tensor data_col);

void encode_rows(torch::Tensor input, torch::Tensor output);

void encode_cols(torch::Tensor input, torch::Tensor output);

void BinarySpatialConvolution_updateOutput(
torch::Tensor input, torch::Tensor output, torch::Tensor weight, torch::Tensor columns,
torch::Tensor bias, torch::Tensor alphas, int nInputPlane,
int kH, int kW, int sH, int sW, int padH, int padW);
