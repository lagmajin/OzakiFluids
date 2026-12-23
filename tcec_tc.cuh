#include <mma.h>
#include <cuda_fp16.h>
template<int kind> __device__ bool tc_in_range(double x){
 if(!isfinite(x))return false;
 if(x==0.0)return true;
 if(kind==0)return fabs(x)>=9.183549615799121e-41&&fabs(x)<=3.3895313892515355e38;
 if(kind==3)return fabs(x)>=2.710505431213761e-20&&fabs(x)<=256.0;
 if(kind>=2)return fabs(x)>=2.3283064365386963e-10&&fabs(x)<=256.0;
 return fabs(x)>=5.960464477539063e-8&&fabs(x)<=65504.0;
}
__device__ int tc_choose_k(double m){
 if(!(m>0.0)||!isfinite(m))return 8;
 double k=log2(32768.0/m);
 int ki=(int)floor(k);
 if(ki<-20)ki=-20;
 if(ki>60)ki=60;
 return ki;
}
template<int kind,int terms=3> __device__ void tc_collision(double*x,double*y,bool&ok){
 using namespace nvcuda;
 using V=typename std::conditional<kind==0,__nv_bfloat16,__half>::type;
 __shared__ __align__(32) V A[4][32*32],B[4][32*32];
 __shared__ __align__(32) float Z[4][32*32];
 int warp=threadIdx.x/32,lane=threadIdx.x%32;
 #pragma unroll
 for(int q=0;q<19;q++)ok&=tc_in_range<kind>(x[q]);
 for(int q=0;q<32;q++)B[warp][q*32+lane]=V(entry(lane,q));
 __syncwarp();
 double d[19];
 for(int q=0;q<19;q++){d[q]=x[q];y[q]=0;}
 for(int p=0;p<terms;p++){
  for(int q=0;q<32;q++){
   V z=V(q<19?(kind>=2?d[q]*(p==0?256.:p==1?524288.:p==2?1073741824.:2199023255552.):d[q]):0.);
   A[warp][lane*32+q]=z;
   if(q<19)d[q]-=double(float(z))*(kind>=2?(p==0?1./256.:p==1?1./524288.:p==2?1./1073741824.:1./2199023255552.):1.);
  }
  __syncwarp();
  for(int block=0;block<2;block++)for(int out=0;out<2;out++){
   wmma::fragment<wmma::matrix_a,16,16,16,V,wmma::row_major> a;
   wmma::fragment<wmma::matrix_b,16,16,16,V,wmma::row_major> b;
   wmma::fragment<wmma::accumulator,16,16,16,float> c;
   wmma::fill_fragment(c,0.f);
   for(int k=0;k<2;k++){
    wmma::load_matrix_sync(a,&A[warp][block*16*32+k*16],32);
    wmma::load_matrix_sync(b,&B[warp][k*16*32+out*16],32);
    wmma::mma_sync(c,a,b,c);
   }
   wmma::store_matrix_sync(&Z[warp][block*16*32+out*16],c,32,wmma::mem_row_major);
  }
  __syncwarp();
  for(int q=0;q<19;q++)y[q]+=double(Z[warp][lane*32+q])*(kind>=2?(p==0?1./256.:p==1?1./524288.:p==2?1./1073741824.:1./2199023255552.):1.);
  __syncwarp();
 }
}
template<int kind,int terms=3,int adaptive=1> __device__ void tc_collision_adaptive(double*x,double*y,bool&ok){
 using namespace nvcuda;
 using V=typename std::conditional<kind==0,__nv_bfloat16,__half>::type;
 __shared__ __align__(32) V A[4][32*32],B[4][32*32];
 __shared__ __align__(32) float Z[4][32*32];
 __shared__ double lmax[4][32];
 __shared__ double wmax[4];
 int warp=threadIdx.x/32,lane=threadIdx.x%32;
 int kbase=8;
 double m=0;
 if(adaptive==1){
  #pragma unroll
  for(int q=0;q<19;q++)m=fmax(m,fabs(x[q]));
  kbase=tc_choose_k(m);
  ok=isfinite(m)&&(m==0.0||(m*ldexp(1.0,kbase)>=2.710505431213761e-20&&m*ldexp(1.0,kbase)<=65504.0));
 }else{
  double local=0;
  #pragma unroll
  for(int q=0;q<19;q++)local=fmax(local,fabs(x[q]));
  lmax[warp][lane]=local;
  __syncwarp();
  if(lane==0){double mm=0;for(int j=0;j<32;j++)mm=fmax(mm,lmax[warp][j]);wmax[warp]=mm;}
  __syncwarp();
  m=wmax[warp];
  kbase=tc_choose_k(m);
  ok=isfinite(m)&&(m==0.0||(m*ldexp(1.0,kbase)>=2.710505431213761e-20&&m*ldexp(1.0,kbase)<=65504.0));
 }
 for(int q=0;q<32;q++)B[warp][q*32+lane]=V(entry(lane,q));
 __syncwarp();
 double d[19];
 for(int q=0;q<19;q++){d[q]=x[q];y[q]=0;}
 for(int p=0;p<terms;p++){
  double scale=ldexp(1.0,kbase+11*p);
  for(int q=0;q<32;q++){
   V z=V(q<19?d[q]*scale:0.);
   A[warp][lane*32+q]=z;
   if(q<19)d[q]-=double(float(z))/scale;
  }
  __syncwarp();
  for(int block=0;block<2;block++)for(int out=0;out<2;out++){
   wmma::fragment<wmma::matrix_a,16,16,16,V,wmma::row_major> a;
   wmma::fragment<wmma::matrix_b,16,16,16,V,wmma::row_major> b;
   wmma::fragment<wmma::accumulator,16,16,16,float> c;
   wmma::fill_fragment(c,0.f);
   for(int k=0;k<2;k++){
    wmma::load_matrix_sync(a,&A[warp][block*16*32+k*16],32);
    wmma::load_matrix_sync(b,&B[warp][k*16*32+out*16],32);
    wmma::mma_sync(c,a,b,c);
   }
   wmma::store_matrix_sync(&Z[warp][block*16*32+out*16],c,32,wmma::mem_row_major);
  }
  __syncwarp();
  for(int q=0;q<19;q++)y[q]+=double(Z[warp][lane*32+q])/scale;
  __syncwarp();
 }
}