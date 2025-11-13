#include <torch/extension.h>

#include "binop.h"
#ifdef WITH_CUDA
#include "binop_cuda.h"
#endif

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode_rows_cpu", &encode_rows_cpu, "Encode rows on CPU");
    m.def("encode_cols_cpu", &encode_cols_cpu, "Encode columns on CPU");
    m.def("binary_gemm_cpu", &binary_gemm_cpu, "Binary GEMM on CPU",
          py::arg("a"), py::arg("b"), py::arg("c"), py::arg("m"), py::arg("nn"), py::arg("k"),
          py::arg("transb"), py::arg("beta"), py::arg("alpha"), py::arg("alphas"));
    m.def("THNN_Bin_SpatialConvolutionMM_updateOutput", &THNN_Bin_SpatialConvolutionMM_updateOutput,
          "Binary spatial convolution (CPU)");

#ifdef WITH_CUDA
    m.def("encode_rows", &encode_rows, "Encode rows on CUDA");
    m.def("encode_cols", &encode_cols, "Encode columns on CUDA");
    m.def("binary_gemm", &binary_gemm, "Binary GEMM on CUDA",
          py::arg("weight"), py::arg("columns_binary"), py::arg("output"), py::arg("m"), py::arg("nn"),
          py::arg("k"), py::arg("transb"), py::arg("alpha"), py::arg("beta"), py::arg("alphas"));
    m.def("BinarySpatialConvolution_updateOutput", &BinarySpatialConvolution_updateOutput,
          "Binary spatial convolution (CUDA)");
#endif
}
