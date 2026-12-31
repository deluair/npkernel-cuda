// One query per lane. Every lane participates in both barriers, even on
// the partial final tile. No n x n weights or residuals cross the bus.
#include <cmath>
#ifndef NP_HOST_TEST
#include <cuda_runtime.h>
#define DEVICE __device__
#else
#define DEVICE
#endif

constexpr int TILE=128, MAX_P=16;
struct Params {
    int n,p,mode;
    int kind[MAX_P];  // 0 Gaussian, 1 WvR, K>=2 AA
    double h[MAX_P];
};
struct Sums { double den=0, num=0, self=0, overlap=0; };

DEVICE void consume(const Params &a, const double *u, const double *tile,
                    int i,int base,int len,Sums &s) {
    for(int j=0;j<len;j++) {
        double w=1, conv=1;
        for(int k=0;k<a.p;k++) {
            const double h=a.h[k], d=fabs(u[k]-tile[k*TILE+j]);
            const int type=a.kind[k];
            if(type==0) {
                const double z=d/h;
                w*=exp(-.5*z*z);
                if(a.mode==3) conv*=exp(-.25*z*z)/(3.544907701811032*h);
            } else if(type==1) {
                const double power=d==0?1:pow(h,d);
                w*=d==0?1:.5*power;
                if(a.mode==3) {
                    double tail=.5*h*h/(1-h*h);
                    conv*=(1-h)*(1-h)*power*(1+tail+(d==0?0:.25*(d-1)));
                }
            } else {
                const double eq=1-h, ne=h/(type-1);
                w*=d==0?eq:ne;
                if(a.mode==3) conv*=d==0?eq*eq+ne*h:ne*(1+eq-ne);
            }
        }
        if(a.mode==3) s.overlap+=conv;
        if(i==base+j) {
            s.self=w;
            if(a.mode!=1) continue;
        }
        s.den+=w;
        if(a.mode<2) s.num+=w*tile[a.p*TILE+j];
    }
}
DEVICE void finish(const Params &a,int i,double y,Sums s,double *out){
    double tr=0, loss;
    if(a.mode<2) {
        double e=y-s.num/s.den;
        loss=e*e;
        if(a.mode==1) tr=s.self/s.den;
    } else {
        double logscale=0;
        for(int k=0;k<a.p;k++){
            if(a.kind[k]==0) logscale-=log(a.h[k])+0.9189385332046727;
            if(a.kind[k]==1) logscale+=log1p(-a.h[k]);
        }
        double logf=log(s.den/(a.n-1))+logscale;
        loss=a.mode==2?-logf:s.overlap/a.n-2*exp(logf);
    }
    out[i]=loss;
    out[a.n+i]=tr;
}

#ifndef NP_HOST_TEST
__global__ void evaluate(Params a,const double *data,double *out) {
    __shared__ double block[(MAX_P+1)*TILE];
    int lane=threadIdx.x, i=blockIdx.x*TILE+lane;
    double u[MAX_P];
    Sums s;
    if(i<a.n) for(int k=0;k<a.p;k++) u[k]=data[k*a.n+i];
    for(int base=0;base<a.n;base+=TILE) {
        int len=min(TILE,a.n-base);
        if(lane<len) for(int k=0;k<=a.p;k++) block[k*TILE+lane]=data[k*a.n+base+lane];
        __syncthreads();
        if(i<a.n) consume(a,u,block,i,base,len,s);
        __syncthreads();
    }
    if(i<a.n) finish(a,i,data[a.p*a.n+i],s,out);
}
#endif

extern "C" int np_cv(int n,int p,int mode,const int *kind,const double *h,
                     const double *data,double *out) {
    if(n<2 || p<1 || p>MAX_P || n>100000000 || mode<0 || mode>3) return -1;
    Params a{n,p,mode,{},{}};
    for(int k=0;k<p;k++){ a.kind[k]=kind[k]; a.h[k]=h[k]; }
#ifdef NP_HOST_TEST
    double block[(MAX_P+1)*TILE],u[MAX_P];
    for(int i=0;i<n;i++){
        Sums s;
        for(int k=0;k<p;k++) u[k]=data[k*n+i];
        for(int base=0;base<n;base+=TILE){
            int len=n-base<TILE?n-base:TILE;
            for(int k=0;k<=p;k++) for(int j=0;j<len;j++) block[k*TILE+j]=data[k*n+base+j];
            consume(a,u,block,i,base,len,s);
        }
        finish(a,i,data[p*n+i],s,out);
    }
    return 0;
#else
    double *device=nullptr;
    size_t input=(p+1)*size_t(n), output=2*size_t(n);
    cudaError_t err=cudaMalloc(&device,(input+output)*sizeof(double));
    if(err!=cudaSuccess) return int(err);
    err=cudaMemcpy(device,data,input*sizeof(double),cudaMemcpyHostToDevice);
    if(err==cudaSuccess){
        evaluate<<<(n+TILE-1)/TILE,TILE>>>(a,device,device+input);
        err=cudaGetLastError();
    }
    if(err==cudaSuccess)
        err=cudaMemcpy(out,device+input,output*sizeof(double),cudaMemcpyDeviceToHost);
    cudaFree(device);
    return int(err);
#endif
}
