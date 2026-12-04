#include "matrix_rect.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

extern void cblas_sgemm(int, int, int, int, int, int, float, const float *, int,
                        const float *, int, float, float *, int);
extern void openblas_set_num_threads(int);
static uint32_t rng = 1234567;
static float sample(void) {
    rng = rng * UINT32_C(1664525) + UINT32_C(1013904223);
    return ((int)(rng >> 16) - 32768) / 32768.0f;
}
static float *buf(size_t n) {
    float *p = malloc((n ? n : 1) * sizeof(float));
    if (!p) abort();
    return p;
}
static int test(int m, int n, int k, int padding) {
    int lda = k + padding, ldb = n + padding, ldc = n + padding;
    if (!lda) lda = 1;
    if (!ldb) ldb = 1;
    if (!ldc) ldc = 1;
    size_t as = (size_t)m*lda, bs = (size_t)k*ldb, cs = (size_t)m*ldc;
    float *a = buf(as), *b = buf(bs), *c = buf(cs+2), *ref = buf(cs+2);
    for (size_t i=0; i<as; i++) a[i] = sample();
    for (size_t i=0; i<bs; i++) b[i] = sample();
    for (size_t i=0; i<cs+2; i++) c[i] = ref[i] = 12345.0f;
    hw3_rect_multiply(m,n,k,a,lda,b,ldb,c+1,ldc);
    if (m && n && k) cblas_sgemm(101,111,111,m,n,k,1.0f,a,lda,b,ldb,0.0f,ref+1,ldc);
    double maxerr=0, maxblas=0;
    int ok = c[0] == 12345.0f && c[cs+1] == 12345.0f;
    for (int i=0; i<m; i++) {
        for (int j=0; j<n; j++) {
            double expected=0;
            for (int q=0; q<k; q++) expected += (double)a[(size_t)i*lda+q]*b[(size_t)q*ldb+j];
            double actual=c[1+(size_t)i*ldc+j], err=fabs(actual-expected);
            if (!isfinite(actual) || err>1e-4+1e-4*fabs(expected)) ok=0;
            if (err>maxerr) maxerr=err;
            if (k) {
                double re=ref[1+(size_t)i*ldc+j], be=fabs(actual-re);
                if (!isfinite(re) || be>1e-4+1e-4*fabs(re)) ok=0;
                if (be>maxblas) maxblas=be;
            }
        }
        for (int j=n; j<ldc; j++) if (c[1+(size_t)i*ldc+j]!=12345.0f) ok=0;
    }
    printf("%s m=%d n=%d k=%d pad=%d max_double_error=%.3g max_blas_difference=%.3g\n",
           ok?"PASS":"FAIL",m,n,k,padding,maxerr,maxblas);
    free(a); free(b); free(c); free(ref);
    return ok;
}
int main(void) {
    openblas_set_num_threads(1);
    const int shapes[][3]={{0,64,128},{5,0,7},{5,7,0},{1,1,1},{5,7,3},{6,16,17},
       {7,17,13},{13,31,29},{12,32,31},{193,195,197},{191,192,193},
       {2500,64,128},{2500,128,64},{625,64,128},{29,513,257},{17,512,65}};
    int ok=1;
    for (size_t i=0; i<sizeof(shapes)/sizeof(shapes[0]); i++)
        for (int p=0; p<=3; p+=3) ok &= test(shapes[i][0],shapes[i][1],shapes[i][2],p);
    return ok?EXIT_SUCCESS:EXIT_FAILURE;
}
