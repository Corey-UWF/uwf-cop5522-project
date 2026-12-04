#ifndef HW3_MATRIX_RECT_H
#define HW3_MATRIX_RECT_H
/* C(m,n) = A(m,k) B(k,n), row-major; lda>=k, ldb>=n, ldc>=n.
 * Nonoverlapping buffers; nonnegative dimensions. C is overwritten, not added.
 * Padding, if present, is untouched. Zero m/n permits null buffers. */
void hw3_rect_multiply(int m, int n, int k,
                       const float *A, int lda, const float *B, int ldb,
                       float *C, int ldc);
#endif
