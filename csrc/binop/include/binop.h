#pragma once

#include <torch/extension.h>

void encode_rows_cpu(torch::Tensor input, torch::Tensor output);
void encode_cols_cpu(torch::Tensor input, torch::Tensor output);
void binary_gemm_cpu(torch::Tensor a, torch::Tensor b, torch::Tensor c, int m, int nn, int k, int transb, int beta, int alpha, torch::Tensor alphas);
void THNN_Bin_SpatialConvolutionMM_updateOutput(
          torch::Tensor input,
          torch::Tensor output,
          torch::Tensor weight,
          torch::Tensor bias,
          torch::Tensor columns,
          torch::Tensor alphas,
          int kH, int kW,
          int dH, int dW,
          int padH, int padW);
