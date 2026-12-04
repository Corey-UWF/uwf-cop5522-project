/* Deterministic synthetic CSR and dense matrices for larger MPI experiments. */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *s) { fprintf(stderr, "%s\n", s); exit(EXIT_FAILURE); }
static void *alloc(size_t n, size_t sz) { void *p=calloc(n,sz); if(!p) die("allocation failed"); return p; }
static int number(const char *s) { char *end; errno=0; long v=strtol(s,&end,10); if(errno||*end||end==s||v<1||v>INT_MAX) die("invalid positive integer"); return (int)v; }
static uint64_t state;
static uint64_t rng(void) { uint64_t z=(state+=UINT64_C(0x9e3779b97f4a7c15)); z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9); z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb); return z^(z>>31); }
static unsigned bounded(unsigned n) { uint64_t x, threshold=(UINT64_C(0)-(uint64_t)n)%n; do {x=rng();} while(x<threshold); return (unsigned)(x%n); }
static FILE *open_out(const char *dir,const char *name) { char path[4096]; int k=snprintf(path,sizeof path,"%s/%s",dir,name); if(k<0||(size_t)k>=sizeof path) die("path too long"); FILE *f=fopen(path,"wx"); if(!f){perror(path);exit(EXIT_FAILURE);} return f; }
static void close_out(FILE *f) { int error=ferror(f); if(fclose(f)||error) die("write failed"); }
static int compare(const void *a,const void *b) { int x=*(const int*)a,y=*(const int*)b; return (x>y)-(x<y); }
static void degrees(int n,int *d) {
    double *w=alloc(n,sizeof *w); for(int i=0;i<n;i++) w[i]=pow(i+1.0,-0.8);
    double lo=0,hi=(n-1)/w[n-1];
    for(int it=0;it<70;it++){ double mid=(lo+hi)/2,s=0; for(int i=0;i<n;i++) s+=fmin(n-1.0,mid*w[i]); if(s>15.0*n) hi=mid; else lo=mid; }
    long long sum=0; for(int i=0;i<n;i++){d[i]=1+(int)floor(fmin(n-1.0,lo*w[i]));sum+=d[i];}
    for(int i=0;sum<16LL*n&&i<n;i++){if(d[i]<n){d[i]++;sum++;}}
    if(sum!=16LL*n) die("degree allocation failed");
    free(w);
}
static void csr(const char *dir,const char *name,int n,int clustered,unsigned seed) {
    int *d=alloc(n,sizeof *d),*seen=alloc(n,sizeof *seen),*cols=alloc(n,sizeof *cols);
    if(clustered) degrees(n,d); else for(int i=0;i<n;i++)d[i]=16;
    FILE *f=open_out(dir,name); fprintf(f,"%d %d %d\n0",n,n,16*n);
    int total=0,max=0; for(int i=0;i<n;i++){total+=d[i];if(d[i]>max)max=d[i];fprintf(f," %d",total);} fputc('\n',f);
    state=seed;
    for(int i=0;i<n;i++){
        /* Sample distinct columns; high-degree rows are contiguous, not communities. */
        if(d[i]>n/2){for(int j=0;j<n;j++)cols[j]=j;for(int j=0;j<d[i];j++){int k=j+(int)bounded((unsigned)(n-j));int tmp=cols[k];cols[k]=cols[j];cols[j]=tmp;}}
        else for(int j=0;j<d[i];){int k=(int)bounded((unsigned)n);if(seen[k]!=i+1){seen[k]=i+1;cols[j++]=k;}}
        qsort(cols,d[i],sizeof *cols,compare);
        for(int j=0;j<d[i];j++)fprintf(f,"%d%c",cols[j],j+1==d[i]?'\n':' ');
    }
    state=(uint64_t)seed+UINT64_C(1000003);
    for(int i=0;i<n;i++) for(int j=0;j<d[i];j++) fprintf(f,"%.8f%c",(1+bounded(8))/256.0,j+1==d[i]?'\n':' ');
    close_out(f); long long top=0; int topn=(n+99)/100;for(int i=0;i<topn;i++)top+=d[i];
    printf("%s: N=%d nnz=%d min_degree=%d max_degree=%d first_1pct_nnz=%lld fraction=%.6f\n",name,n,total,d[n-1],max,top,(double)top/total);
    free(d);free(seen);free(cols);
}
static void dense(const char *dir,const char *name,int r,int c,unsigned seed) {
    FILE *f=open_out(dir,name); fprintf(f,"%d %d\n",r,c);state=seed;
    char lut[128][16];for(int i=0;i<128;i++)snprintf(lut[i],sizeof lut[i],"%.8f",(i+1)/256.0);
    for(int i=0;i<r;i++) for(int j=0;j<c;j++){fputs(lut[bounded(128)],f);fputc(j+1==c?'\n':' ',f);}
    close_out(f);
}
int main(int argc,char **argv){
    if(argc!=6)die("Usage: generate_scaling_inputs N F H existing_output_directory seed");
    int n=number(argv[1]),f=number(argv[2]),h=number(argv[3]);unsigned seed=(unsigned)number(argv[5]);
    if(n<32||16LL*n>INT_MAX||1LL*n*f>INT_MAX||1LL*n*h>INT_MAX||1LL*f*h>INT_MAX)die("dimensions violate CSR/MPI limits");
    printf("generator=v1 N=%d F=%d H=%d seed=%u exponent=0.8 average_degree=16\n",n,f,h,seed);
    csr(argv[4],"regular-A.csr",n,0,seed);csr(argv[4],"clustered-strong-A.csr",n,1,seed);
    dense(argv[4],"X.dense",n,f,seed+17);dense(argv[4],"W.dense",f,h,seed+31);
    return 0;
}
