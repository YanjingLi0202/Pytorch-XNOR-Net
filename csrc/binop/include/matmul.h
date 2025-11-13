#pragma once

#include <cstdint>
#include <cstring>
#include "libpopcnt.h"

#define MC  256
#define KC  64
#define NC  256

#define MR  4
#define NR  4
#define ENCODE_BIT 32
#define MASK(a) ( (a) + ( -(a) & -((0)>(a)) ) )
static const uint32_t UBIT = ~0u;
//
//  Local buffers for storing panels from A, B and C
//
static uint32_t _A[MC*KC];
static uint32_t _B[KC*NC];

static inline uint32_t popcnt32(uint32_t x)
{
#if defined(__CUDA_ARCH__)
    return __popc(x);
#elif defined(__GNUG__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcount(x));
#else
    return popcnt(x);
#endif
}
//
//  Packing complete panels from A (i.e. without padding)
//
static inline void
pack_MRxk(int k, uint32_t *A, int incRowA, int incColA, uint32_t *buffer){
    for (int j=0; j<k; ++j) {
        for (int i=0; i<MR; ++i) {
            buffer[i] = A[i*incRowA];
        }
        buffer += MR;
        A      += incColA;
    }
}

//
//  Packing panels from A with padding if required
//
static inline void
pack_A(int mc, int kc, uint32_t *A, int incRowA, int incColA, uint32_t *buffer){
    int mp  = mc / MR;
    int _mr = mc % MR;

    for (int i=0; i<mp; ++i) {
        pack_MRxk(kc, A, incRowA, incColA, buffer);
        buffer += kc*MR;
        A      += MR*incRowA;
    }
    if (_mr>0) {
        for (int j=0; j<kc; ++j) {
            for (int i=0; i<_mr; ++i) {
                buffer[i] = A[i*incRowA];
            }
            for (int i=_mr; i<MR; ++i) {
                buffer[i] = UBIT;
            }
            buffer += MR;
            A      += incColA;
        }
    }
}

//
//  Packing complete panels from B (i.e. without padding)
//
static inline void
pack_kxNR(int k, uint32_t *B, int incRowB, int incColB, uint32_t *buffer){
    for (int i=0; i<k; ++i) {
        for (int j=0; j<NR; ++j) {
            buffer[j] = B[j*incColB];
        }
        buffer += NR;
        B      += incRowB;
    }
}

//
//  Packing panels from B with padding if required
//
static inline void
pack_B(int kc, int nc, uint32_t *B, int incRowB, int incColB, uint32_t *buffer){
    int np  = nc / NR;
    int _nr = nc % NR;

    for (int j=0; j<np; ++j) {
        pack_kxNR(kc, B, incRowB, incColB, buffer);
        buffer += kc*NR;
        B      += NR*incColB;
    }
    if (_nr>0) {
        for (int i=0; i<kc; ++i) {
            for (int j=0; j<_nr; ++j) {
                buffer[j] = B[j*incColB];
            }
            for (int j=_nr; j<NR; ++j) {
                buffer[j] = UBIT;
            }
            buffer += NR;
            B      += incRowB;
        }
    }
}


//
//  Micro kernel for multiplying panels from A and B.
//
static inline void
dgemm_micro_kernel(int m, int n, int kc, uint32_t *A, uint32_t *B, int beta, float *C, int incRowC, int incColC)
{
    int AB[MR*NR];

    for (int l=0; l<MR*NR; ++l) {
        AB[l] = 0;
    }

    for (int l=0; l<kc; ++l) {
        for (int j=0; j<NR; ++j) {
            for (int i=0; i<MR; ++i) {
                AB[i+j*MR] -= popcnt32(MASK(A[i]^B[j]))<<1;
            }
        }
        A += MR;
        B += NR;
    }

    if (!beta) {
        for (int j=0; j<n; ++j) {
            for (int i=0; i<m; ++i) {
                C[i*incRowC+j*incColC] += 0;
            }
        }
    }
    for (int j=0; j<n; ++j) {
        for (int i=0; i<m; ++i) {
            C[i*incRowC+j*incColC] += AB[i+j*MR];
        }
    }
}

//
//  Compute X *= alpha
//
static inline void
dgescal(int m,
        int n,
        int beta,
        float *X,
        int incRowX,
        int incColX)
{
    if (!beta) {
        for (int j=0; j<n; ++j) {
            for (int i=0; i<m; ++i) {
                X[i*incRowX+j*incColX] = 0;
            }
        }
    }
}

//
//  Macro Kernel for multiplying blocks of A and B. Buffers _A and _B hold packed panels.
//
static inline void
dgemm_macro_kernel(int     mc,
                   int     nc,
                   int     kc,
                   int     beta,
                   float  *C,
                   int     incRowC,
                   int     incColC)
{
    int mp = (mc+MR-1) / MR;
    int np = (nc+NR-1) / NR;

    int _mr = mc % MR;
    int _nr = nc % NR;

#pragma omp parallel for schedule(dynamic)
    for (int j=0; j<np; ++j) {
        int nr = (j!=np-1 || _nr==0) ? NR : _nr;
        for (int i=0; i<mp; ++i) {
            int mr = (i!=mp-1 || _mr==0) ? MR : _mr;
            float* C_block = &C[i*MR*incRowC+j*NR*incColC];
            if (mr==MR && nr==NR) {
                dgemm_micro_kernel(mr, nr, kc, &_A[i*kc*MR], &_B[j*kc*NR], beta, C_block, incRowC, incColC);
            } else {
                dgescal(mr, nr, beta, C_block, incRowC, incColC);
                dgemm_micro_kernel(mr, nr, kc, &_A[i*kc*MR], &_B[j*kc*NR], 0, C_block, incRowC, incColC);
            }
        }
    }
}

//
//  Compute C <- beta*C + A*B, beta = 0 or 1
//
static inline void
dgemm_nn(int            m,
         int            n,
         int            kk,
         uint32_t      *A,
         int            incRowA,
         int            incColA,
         uint32_t      *B,
         int            incRowB,
         int            incColB,
         float         *C,
         int            incRowC,
         int            incColC,
         int            beta,
         int            alpha,
         float         *alphas)
{
    int k = 1 + (kk - 1) / ENCODE_BIT;
    int mb = (m+MC-1) / MC;
    int nb = (n+NC-1) / NC;
    int kb = (k+KC-1) / KC;

    int _mc = m % MC;
    int _nc = n % NC;
    int _kc = k % KC;

    for (int j=0; j<nb; ++j) {
        int nc = (j!=nb-1 || _nc==0) ? NC : _nc;
        for (int l=0; l<kb; ++l) {
            int kc = (l!=kb-1 || _kc==0) ? KC : _kc;
            int _beta = (l==0) ? beta : 1;

            pack_B(kc, nc,
                   &B[l*KC*incRowB+j*NC*incColB], incRowB, incColB,
                   _B);

            for (int i=0; i<mb; ++i) {
                int mc = (i!=mb-1 || _mc==0) ? MC : _mc;

                pack_A(mc, kc,
                       &A[i*MC*incRowA+l*KC*incColA], incRowA, incColA,
                       _A);

                dgemm_macro_kernel(mc, nc, kc, _beta,
                                   &C[i*MC*incRowC+j*NC*incColC],
                                   incRowC, incColC);
            }
        }
    }

    for(int i=0; i<m; i++){
        for(int j=0; j<n; j++){
            C[i*n+j] += kk;
        }
    }
    if(alpha){
        for(int i=0; i<m; i++){
            for(int j=0; j<n; j++){
                C[i*n+j] *= alphas[i];
            }
        }
    }
}

