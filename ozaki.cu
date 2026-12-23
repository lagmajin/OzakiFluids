#include <mma.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstdint>
#define CK(x) do { auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e)); exit(1);} }while(0)
constexpr int T=16;
__global__ void multiply(const int8_t* a,const int8_t* b,int* c,int n,int mod){
 __shared__ int8_t x[T][T],y[T][T];
 int row=blockIdx.y*T+threadIdx.y,col=blockIdx.x*T+threadIdx.x;
 int v=0;
 for(int k=0;k<n;k+=T){
  x[threadIdx.y][threadIdx.x]=(row<n && k+threadIdx.x<n)?a[row*n+k+threadIdx.x]:0;
  y[threadIdx.y][threadIdx.x]=(col<n && k+threadIdx.y<n)?b[(k+threadIdx.y)*n+col]:0;
  __syncthreads();
  #pragma unroll
  for(int j=0;j<T;j++) v+=int(x[threadIdx.y][j])*int(y[j][threadIdx.x]);
  __syncthreads();
 }
 if(row<n && col<n)c[row*n+col]=v%mod;
}
__global__ void tensor(const int8_t* a,const int8_t* b,int* c,int n){
 using namespace nvcuda;
 int row=blockIdx.y*16,col=blockIdx.x*16;
 wmma::fragment<wmma::matrix_a,16,16,16,signed char,wmma::row_major> x;
 wmma::fragment<wmma::matrix_b,16,16,16,signed char,wmma::row_major> y;
 wmma::fragment<wmma::accumulator,16,16,16,int> z;
 wmma::fill_fragment(z,0);
 for(int k=0;k<n;k+=16){
  wmma::load_matrix_sync(x,a+row*n+k,n);
  wmma::load_matrix_sync(y,b+k*n+col,n);
  wmma::mma_sync(z,x,y,z);
 }
 wmma::store_matrix_sync(c+row*n+col,z,n,wmma::mem_row_major);
}
__global__ void tiled(const int8_t* a,const int8_t* b,int* c,int n){
 using namespace nvcuda;
 __shared__ __align__(32) signed char sa[64][32],sb[32][64];
 int tid=threadIdx.x,warp=tid/32,wr=warp/4,wc=warp%4;
 int row=blockIdx.y*64,col=blockIdx.x*64;
 wmma::fragment<wmma::accumulator,16,16,16,int> z;
 wmma::fill_fragment(z,0);
 for(int k=0;k<n;k+=32){
  for(int p=tid;p<64*32;p+=512){
   sa[p/32][p%32]=a[(row+p/32)*n+k+p%32];
   sb[p/64][p%64]=b[(k+p/64)*n+col+p%64];
  }
  __syncthreads();
  for(int kk=0;kk<32;kk+=16){
   wmma::fragment<wmma::matrix_a,16,16,16,signed char,wmma::row_major> x;
   wmma::fragment<wmma::matrix_b,16,16,16,signed char,wmma::row_major> y;
   wmma::load_matrix_sync(x,&sa[wr*16][kk],32);
   wmma::load_matrix_sync(y,&sb[kk][wc*16],64);
   wmma::mma_sync(z,x,y,z);
  }
  __syncthreads();
 }
 wmma::store_matrix_sync(c+(row+wr*16)*n+col+wc*16,z,n,wmma::mem_row_major);
}
int main(int argc,char**argv){
 int n=argc>1?atoi(argv[1]):256;
 if(n<1||n>2048)return 2;
 size_t N=size_t(n)*n;
 std::vector<int> A(N),B(N);
 uint32_t seed=123;
 auto rnd=[&](){seed=1664525*seed+1013904223;return int((seed>>16)%201)-100;};
 for(auto&v:A)v=rnd(); for(auto&v:B)v=rnd();
 int mods[]={101,103,107,109,113}; int64_t M=1;
 int64_t maxrow=0,maxb=0;
 for(int i=0;i<n;i++){int64_t row=0;for(int k=0;k<n;k++)row+=abs(A[i*n+k]);maxrow=std::max(maxrow,row);}
 for(int v:B)maxb=std::max(maxb,int64_t(abs(v)));
 int64_t H=maxrow*maxb;
 int L=0;while(M<=2*H && L<5)M*=mods[L++];
 if(M<=2*H)return 3;
 int8_t *da,*db; int*dc;
 CK(cudaMalloc(&da,N)); CK(cudaMalloc(&db,N)); CK(cudaMalloc(&dc,N*sizeof(int)));
 std::vector<int8_t> a(N),b(N);
 std::vector<int> c(N);
 std::vector<std::vector<int>> residues(5,std::vector<int>(N));
 cudaEvent_t start,end; CK(cudaEventCreate(&start)); CK(cudaEventCreate(&end));
 float total=0;
 for(int h=0;h<L;h++){
  int m=mods[h];
  for(size_t i=0;i<N;i++){a[i]=int8_t(((A[i]%m+m+m/2)%m)-m/2);b[i]=int8_t(((B[i]%m+m+m/2)%m)-m/2);}
  CK(cudaMemcpy(da,a.data(),N,cudaMemcpyHostToDevice)); CK(cudaMemcpy(db,b.data(),N,cudaMemcpyHostToDevice));
  dim3 block(T,T),grid((n+T-1)/T,(n+T-1)/T);
  if(n%64==0) tiled<<<dim3(n/64,n/64),512>>>(da,db,dc,n); else if(n%16==0) tensor<<<dim3(n/16,n/16),32>>>(da,db,dc,n); else multiply<<<grid,block>>>(da,db,dc,n,m); CK(cudaGetLastError());
  CK(cudaEventRecord(start));
  for(int rep=0;rep<10;rep++)if(n%64==0) tiled<<<dim3(n/64,n/64),512>>>(da,db,dc,n); else if(n%16==0) tensor<<<dim3(n/16,n/16),32>>>(da,db,dc,n); else multiply<<<grid,block>>>(da,db,dc,n,m);
  CK(cudaEventRecord(end)); CK(cudaEventSynchronize(end));
  float ms; CK(cudaEventElapsedTime(&ms,start,end)); total+=ms/10;
  CK(cudaMemcpy(c.data(),dc,N*sizeof(int),cudaMemcpyDeviceToHost));
  for(size_t i=0;i<N;i++)residues[h][i]=(c[i]%m+m)%m;
 }
 // CRT with small exact integer arithmetic
 int64_t weight[5];
 for(int h=0;h<L;h++){
  int64_t q=M/mods[h]; int inv=1;
  while((q*inv)%mods[h]!=1)inv++;
  weight[h]=q*inv;
 }
 int errors=0;
 for(int i=0;i<n;i++)for(int j=0;j<n;j++){
  int64_t v=0;for(int h=0;h<L;h++)v+=weight[h]*residues[h][i*n+j];
  v%=M;if(v>M/2)v-=M;
  int64_t ref=0;for(int k=0;k<n;k++)ref+=A[i*n+k]*B[k*n+j];
  errors+=v!=ref;
 }
 printf("n=%d moduli=%d kernel_ms=%.4f mismatches=%d bound=%lld M=%lld\n",n,L,total,errors,(long long)H,(long long)M);
 CK(cudaFree(da));CK(cudaFree(db));CK(cudaFree(dc));CK(cudaEventDestroy(start));CK(cudaEventDestroy(end));
 return errors?1:0;
}




