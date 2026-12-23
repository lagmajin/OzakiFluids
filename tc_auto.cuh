#include <mma.h>
#include <cuda_bf16.h>
template<int tol_id>
__device__ void tc_collision_auto_bf16(double*x,double*y,bool&ok,unsigned long long* terms,unsigned long long* calls){
 using namespace nvcuda;
 using V=__nv_bfloat16;
 __shared__ __align__(32) V A[4][32*32],B[4][32*32];
 __shared__ __align__(32) float Z[4][32*32];
 __shared__ double ccoeff[32];
 __shared__ double rtmp[4][32];
 __shared__ double rmax[4];
 int warp=threadIdx.x/32,lane=threadIdx.x%32;
 if(lane==0){
  #pragma unroll
  for(int q=0;q<19;q++){
   double s=0;
   #pragma unroll
   for(int out=0;out<32;out++)s+=fabs((double)entry(out,q));
   ccoeff[q]=s;
  }
 }
 __syncthreads();
 __syncwarp();
 for(int q=0;q<32;q++)B[warp][q*32+lane]=V(entry(lane,q));
 __syncwarp();
 double d[19],x0[19];
 #pragma unroll
 for(int q=0;q<19;q++){d[q]=x[q];x0[q]=x[q];y[q]=0;}
 double scale=0;
 #pragma unroll
 for(int q=0;q<19;q++)scale+=fabs(x0[q])*ccoeff[q];
 double tol=tol_id==1?1e-6:tol_id==2?1e-9:1e-10;
 int used=0;
 bool go=true;
 #pragma unroll
 for(int p=0;p<4;p++){
  if(p>=2){
   double est=0;
   #pragma unroll
   for(int q=0;q<19;q++)est+=fabs(d[q])*ccoeff[q];
   double rel=scale>0?est/scale:0.0;
   rtmp[warp][lane]=rel;
   __syncwarp();
   if(lane==0){double m=0;for(int j=0;j<32;j++)m=fmax(m,rtmp[warp][j]);rmax[warp]=m;}
   __syncwarp();
   if(rmax[warp]<=tol)go=false;
  }
  if(!go)break;
  #pragma unroll
  for(int q=0;q<32;q++){
   V z=V(q<19?d[q]:0.);
   A[warp][lane*32+q]=z;
   if(q<19)d[q]-=double(float(z));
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
  #pragma unroll
  for(int q=0;q<19;q++)y[q]+=double(Z[warp][lane*32+q]);
  __syncwarp();
  used++;
 }
 if(terms)atomicAdd(terms,(unsigned long long)used);
 if(calls)atomicAdd(calls,1ull);
 ok=true;
}