#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <chrono>
#include <algorithm>
#define CK(x) do{auto r=(x);if(r!=cudaSuccess){fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(r));exit(2);}}while(0)
template<typename T>T* mem(size_t n){T*p;CK(cudaMalloc(&p,n*sizeof(T)));return p;}
// +x,-x,+y,-y,+z,-z, then six opposite face-diagonal pairs.
__host__ __device__ constexpr int cx(int q){return q==0||q>=15||(q>=3&&q<=6)?0:(q%2?1:-1);}
__host__ __device__ constexpr int cy(int q){return (q==3||q==7||q==10||q==15||q==17)?1:(q==4||q==8||q==9||q==16||q==18)?-1:0;}
__host__ __device__ constexpr int cz(int q){return (q==5||q==11||q==14||q==15||q==18)?1:(q==6||q==12||q==13||q==16||q==17)?-1:0;}
__device__ constexpr int opp(int q){return q==0?0:q%2?q+1:q-1;}
__device__ constexpr float wt(int q){return q==0?1.f/3:q<=6?1.f/18:1.f/36;}
struct Grid{int h,L,N;unsigned char* solid;unsigned long long* bad;};
__device__ bool wall(int i,Grid g){
 int h=g.h; float x=(i%g.L+.5f)/h,y=(i/g.L%h+.5f)/h,z=(i/g.L/h+.5f)/h;
 return y<1.f/h||y>1-1.f/h||z<1.f/h||z>1-1.f/h||
 (x-.83f)*(x-.83f)+(y-.42f)*(y-.42f)+(z-.57f)*(z-.57f)<.16f*.16f||
 (x>1.49f&&x<1.68f&&y>.59f&&z<.69f);
}
template<class T> __device__ float get(T x,int q){if constexpr(sizeof(T)==2)return __half2float(x)+wt(q);else return x;}
template<class T> __device__ T pack(float x,int q){if constexpr(sizeof(T)==2)return __float2half_rn(x-wt(q));else return x;}
__device__ float eq(int q,float rho,float u,float v,float w){
 float t=cx(q)*u+cy(q)*v+cz(q)*w;
 return wt(q)*rho*(1.f+3.f*t+4.5f*t*t-1.5f*(u*u+v*v+w*w));
}
template<class T> __global__ void init(T*a,Grid g,bool aa){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 g.solid[i]=wall(i,g);
 #pragma unroll
 for(int q=0;q<19;q++)a[size_t(aa?opp(q):q)*g.N+i]=pack<T>(eq(q,1,.04f,0,0),q);
}
__host__ __device__ constexpr int coef(int j,int q){return q>=19?0:j==0?1:j==1?cx(q):j==2?cy(q):cz(q);}
__device__ constexpr int weights(int j,int q){return int((coef(j,q)&255u)|((coef(j,q+1)&255u)<<8)|((coef(j,q+2)&255u)<<16)|((coef(j,q+3)&255u)<<24));}
// 4 base-128 digits of f*2^29 are exact on [1/64,1/2). Fallback outside.
template<int mode> __device__ float4 moments(float* f,Grid g){
 if constexpr(mode==3){
  bool ok=true;
  #pragma unroll
  for(int q=0;q<19;q++)ok&=(f[q]>=.015625f&&f[q]<.5f);
  if(ok){
   double a[4]={};
   #pragma unroll
   for(int d=3;d>=0;d--){
    int s[4]={};
    #pragma unroll
    for(int q=0;q<20;q+=4){
     int p=0;
     #pragma unroll
     for(int l=0;l<4;l++)if(q+l<19)p|=((int(f[q+l]*536870912.f)>>(7*d))&127)<<(8*l);
     #pragma unroll
     for(int j=0;j<4;j++)s[j]=__dp4a(p,weights(j,q),s[j]);
    }
    #pragma unroll
    for(int j=0;j<4;j++)a[j]=128.*a[j]+s[j];
   }
   return make_float4(a[0]*0x1p-29,a[1]*0x1p-29,a[2]*0x1p-29,a[3]*0x1p-29);
  }
  atomicAdd(g.bad,1ull);
 }
 using R=typename std::conditional<(mode==3||mode==4),double,float>::type;
 R a=0,b=0,c=0,d=0;
 #pragma unroll
 for(int q=0;q<19;q++){a+=R(f[q]);b+=cx(q)*R(f[q]);c+=cy(q)*R(f[q]);d+=cz(q)*R(f[q]);}
 return make_float4(a,b,c,d);
}
template<class T,int mode> __global__ void evolve(T*a,T*b,Grid g){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(g.solid[i])return;
 float f[19];
 #pragma unroll
 for(int q=0;q<19;q++){
  if constexpr(mode==7||mode==9)f[q]=get(a[i+size_t(q)*g.N],q);
  else if constexpr(mode==-1)f[q]=get(b[i+size_t(q)*g.N],q);
  else{
   int x=i%g.L; int j=i-cx(q)-g.L*(cy(q)+g.h*cz(q))+(x<cx(q)?g.L:x-cx(q)>=g.L?-g.L:0);
   if constexpr(mode==8||mode==10)f[q]=g.solid[j]?get(a[i+size_t(q)*g.N],q):get(a[j+size_t(opp(q))*g.N],q);
   else f[q]=g.solid[j]?get(a[i+size_t(opp(q))*g.N],q):get(a[j+size_t(q)*g.N],q);
  }
  if constexpr(mode==0)b[i+size_t(q)*g.N]=pack<T>(f[q],q);
 }
 if constexpr(mode!=0){
  float4 m=moments<(mode==5||mode==9||mode==10)?3:mode>(f,g);
  if constexpr(mode==5){
    auto ref=moments<4>(f,g);
    if(m.x!=ref.x||m.y!=ref.y||m.z!=ref.z||m.w!=ref.w)asm("trap;");
  }
  float u=m.y/m.x,v=m.z/m.x,w=m.w/m.x;
  // BGK tau=0.62, nu=.04, constant acceleration via shifted equilibrium
  #pragma unroll
  for(int q=0;q<19;q++){
   float e=eq(q,m.x,u+.62f*2.e-6f,v,w);
   T value=pack<T>(f[q]+(e-f[q])*(1.f/.62f),q);
   if constexpr(mode==7||mode==9)a[i+size_t(opp(q))*g.N]=value;
   else if constexpr(mode==8||mode==10){
    int x=i%g.L;
    int j=i+cx(q)+g.L*(cy(q)+g.h*cz(q))+(x+cx(q)<0?g.L:x+cx(q)>=g.L?-g.L:0);
    if(g.solid[j])a[i+size_t(opp(q))*g.N]=value;
    else a[j+size_t(q)*g.N]=value;
   }else b[i+size_t(q)*g.N]=value;
  }
 }
}
template<class T> __global__ void sample(T*a,Grid g,float4* field,bool aa,int offset){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 int local=i;i+=offset;
 if(g.solid[i]){field[local]={};return;}
 float f[19];
 #pragma unroll
 for(int q=0;q<19;q++)f[q]=get(a[i+size_t(aa?opp(q):q)*g.N],q);
 float4 m=moments<4>(f,g);
 field[local]=make_float4(m.x,m.y/m.x,m.z/m.x,m.w/m.x);
}
template<class T> void simulate(Grid g,int mode,int steps,int reps,const char* prefix){
 T*a=mem<T>(19ull*g.N),*b=mode>=7?nullptr:mem<T>(19ull*g.N);
 int B=g.N/256;std::vector<double> times;
 for(int r=-1;r<reps;r++){
  init<<<B,256>>>(a,g,mode>=7);CK(cudaMemset(g.bad,0,8));CK(cudaDeviceSynchronize());
  auto t=std::chrono::steady_clock::now();
  for(int k=0;k<(r<0?5:steps);k++){
   if(mode>=7){
    if(mode==7){if(k%2==0)evolve<T,8><<<B,256>>>(a,nullptr,g);else evolve<T,7><<<B,256>>>(a,nullptr,g);}
    else {if(k%2==0)evolve<T,10><<<B,256>>>(a,nullptr,g);else evolve<T,9><<<B,256>>>(a,nullptr,g);}
    continue;
   }
   if(mode==0){evolve<T,0><<<B,256>>>(a,b,g);evolve<T,-1><<<B,256>>>(a,b,g);}
   else if(mode==3||mode==6)evolve<T,3><<<B,256>>>(a,b,g);
   else if(mode==5)evolve<T,5><<<B,256>>>(a,b,g);
   else if(mode==4)evolve<T,4><<<B,256>>>(a,b,g);
   else evolve<T,1><<<B,256>>>(a,b,g);
   std::swap(a,b);
  }
  CK(cudaDeviceSynchronize());
  if(r>=0)times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/steps);
 }
 unsigned long long bad;CK(cudaMemcpy(&bad,g.bad,8,cudaMemcpyDeviceToHost));CK(cudaFree(b));
 int chunk=std::min(g.N,1048576);float4* field=mem<float4>(chunk);
 std::vector<float4> host(g.N);
 for(int off=0;off<g.N;off+=chunk){
  int len=std::min(chunk,g.N-off);
  sample<<<len/256,256>>>(a,g,field,mode>=7&&steps%2==0,off);
  CK(cudaMemcpy(host.data()+off,field,len*sizeof(float4),cudaMemcpyDeviceToHost));
 }
 double mass=0,ux=0,trans=0,maxv=0;int count=0,back=0;
 for(auto v:host)if(v.x!=0){count++;mass+=v.x;ux+=v.y;trans+=v.z*v.z+v.w*v.w;maxv=std::max(maxv,sqrt(double(v.y*v.y+v.z*v.z+v.w*v.w)));back+=v.y<0;}
 std::sort(times.begin(),times.end());double ms=times[reps/2];
 printf("h=%d steps=%d mode=%d median_ms=%.6f min=%.5f max=%.5f MLUPS=%.2f fluid=%d rho-1=%.8g meanUx=%.7g crossRMS=%.7g peak=%.6g reverse=%d fallback=%llu\n",g.h,steps,mode,ms,times.front(),times.back(),count/ms/1000,count,mass/count-1,ux/count,sqrt(trans/count),maxv,back,bad);fflush(stdout);
 if(!std::isfinite(mass+ux+trans)||fabs(mass/count-1)>.005||maxv>.25)exit(5);
 if(prefix){FILE*f=fopen(prefix,"wb");if(!f||fwrite(host.data(),16,g.N,f)!=size_t(g.N))exit(6);fclose(f);}
 CK(cudaFree(a));CK(cudaFree(field));
}
#ifndef NO_DUCT_MAIN
int main(int argc,char**argv){
 if(argc<5){puts("duct H steps mode reps [field.bin]");return 1;}
 int h=atoi(argv[1]),s=atoi(argv[2]),m=atoi(argv[3]),r=atoi(argv[4]);
 if(h<16||h%16||h>384||s<1||m<0||m>8||(m>=7&&s%2)||r<1||r%2==0)return 1;
 int N=3*h*h*h;size_t avail,total;CK(cudaMemGetInfo(&avail,&total));
 if((m>=7?39ull:(m==2||m==6)?77ull:153ull)*N+900ull*1024*1024>avail){puts("memory guard");return 4;}
 Grid g{h,3*h,N,mem<unsigned char>(N),mem<unsigned long long>(1)};
 if(m==2||m==6||m>=7)simulate<__half>(g,m,s,r,argc>5?argv[5]:nullptr);
 else simulate<float>(g,m,s,r,argc>5?argv[5]:nullptr);
}
#endif
