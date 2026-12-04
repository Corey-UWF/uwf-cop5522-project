#include "matrix_rect.h"

#include <stdlib.h>
#include <string.h>

/*
 * Homework 3 local kernel, adapted to rectangular matrices:
 * BLOCK_SIZE x BLOCK_SIZE cache tiles in (ii, jj, kk) order, with an explicit
 * SIMD microkernel that keeps an MR x NR tile of C in vector registers for a
 * whole k tile.
 */
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 192
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#define VL 16
typedef __m512 vreg;
#define VLOAD(p) _mm512_loadu_ps(p)
#define VSTORE(p, v) _mm512_storeu_ps((p), (v))
#define VBROADCAST(x) _mm512_set1_ps(x)
#define VFMA(a, b, c) _mm512_fmadd_ps((a), (b), (c))
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define VL 8
typedef __m256 vreg;
#define VLOAD(p) _mm256_loadu_ps(p)
#define VSTORE(p, v) _mm256_storeu_ps((p), (v))
#define VBROADCAST(x) _mm256_set1_ps(x)
#define VFMA(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
/* Portable fallback for CPUs without AVX2/FMA: GCC vector extensions. */
#define VL 8
typedef float vreg __attribute__((vector_size(VL*sizeof(float))));
typedef float vreg_mem
    __attribute__((vector_size(VL*sizeof(float)), aligned(4), may_alias));
#define VLOAD(p) (*(const vreg_mem *) (p))
#define VSTORE(p, v) (*(vreg_mem *) (p) = (v))
#define VBROADCAST(x) ((vreg) {0} + (x))
#define VFMA(a, b, c) ((a)*(b) + (c))
#endif

/* MR*NV accumulators must fit in registers: 32 with AVX-512, 16 with AVX2. */
#ifndef MR
#ifdef __AVX512F__
#define MR 12
#else
#define MR 6
#endif
#endif
#define NV 2
#define NR (NV*VL)

static int minimum(int left, int right)
{
    return left < right ? left : right;
}

static void update_generic(const float * restrict A, const float * restrict B,
                           float * restrict C, int lda, int ldb, int ldc,
                           int row_begin, int row_end,
                           int col_begin, int col_end,
                           int k_begin, int k_end)
{
    int row, k, j;

    for(row = row_begin; row < row_end; row++)
    {
        float * restrict c = &C[(size_t) row*ldc];

        for(k = k_begin; k < k_end; k++)
        {
            const float aik = A[(size_t) row*lda+k];
            const float * restrict b = &B[(size_t) k*ldb];

            for(j = col_begin; j < col_end; j++)
                c[j] += aik*b[j];
        }
    }
}

static void update_microkernel(const float * restrict A,
                               const float * restrict B,
                               float * restrict C, int lda, int ldb, int ldc,
                               int row, int col, int k_begin, int k_end)
{
    vreg acc[MR][NV];
    int r, x, k;

    #pragma GCC unroll 16
    for(r = 0; r < MR; r++)
        #pragma GCC unroll 4
        for(x = 0; x < NV; x++)
            acc[r][x] = VLOAD(&C[(size_t) (row+r)*ldc+col+x*VL]);

    for(k = k_begin; k < k_end; k++)
    {
        const float *b = &B[(size_t) k*ldb+col];
        vreg bv[NV];

        #pragma GCC unroll 4
        for(x = 0; x < NV; x++)
            bv[x] = VLOAD(&b[x*VL]);

        #pragma GCC unroll 16
        for(r = 0; r < MR; r++)
        {
            const vreg a = VBROADCAST(A[(size_t) (row+r)*lda+k]);

            #pragma GCC unroll 4
            for(x = 0; x < NV; x++)
                acc[r][x] = VFMA(a, bv[x], acc[r][x]);
        }
    }

    #pragma GCC unroll 16
    for(r = 0; r < MR; r++)
        #pragma GCC unroll 4
        for(x = 0; x < NV; x++)
            VSTORE(&C[(size_t) (row+r)*ldc+col+x*VL], acc[r][x]);
}

/* C[i_begin:i_end, jj:j_end] += A[i_begin:i_end, kk:k_end] B[kk:k_end, jj:j_end] */
static void update_tile(const float * restrict A, const float * restrict B,
                        float * restrict C, int lda, int ldb, int ldc,
                        int i_begin, int i_end, int jj, int j_end,
                        int kk, int k_end)
{
    const int col_full = jj + (j_end - jj)/NR*NR;
    int row;

    for(row = i_begin; row + MR <= i_end; row += MR)
    {
        int col;

        for(col = jj; col < col_full; col += NR)
            update_microkernel(A, B, C, lda, ldb, ldc, row, col, kk, k_end);

        update_generic(A, B, C, lda, ldb, ldc, row, row + MR, col_full, j_end,
                       kk, k_end);
    }

    update_generic(A, B, C, lda, ldb, ldc, row, i_end, jj, j_end, kk, k_end);
}

/* C = A B, with arbitrary rectangular extents and independent row strides.
 * No input packing or padding is assumed. Zeroing is included in the kernel
 * time, as required to match SGEMM beta=0 overwrite semantics.
 */
void hw3_rect_multiply(int m, int n, int k,
                       const float *A, int lda, const float *B, int ldb,
                       float *C, int ldc)
{
    if (m <= 0 || n <= 0) return;
    for (int i = 0; i < m; ++i)
        memset(C + (size_t)i*ldc, 0, (size_t)n*sizeof(float));
    for (int ii = 0; ii < m; ii += BLOCK_SIZE) {
        const int i_end = ii + minimum(BLOCK_SIZE, m - ii);
        for (int jj = 0; jj < n; jj += BLOCK_SIZE) {
            const int j_end = jj + minimum(BLOCK_SIZE, n - jj);
            for (int kk = 0; kk < k; kk += BLOCK_SIZE)
                update_tile(A, B, C, lda, ldb, ldc, ii, i_end, jj, j_end,
                            kk, kk + minimum(BLOCK_SIZE, k - kk));
        }
    }
}
