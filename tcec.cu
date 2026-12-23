#include <cuda_bf16.h>
#define main duct_driver
#include "duct64.cu"
#undef main
#include "mrt.cuh"
#include "compact.cuh"
#include "twomod.cuh"
#include "tcec_tc.cuh"
#include "tc_auto.cuh"
__device__ unsigned long long g_auto_terms=0;
__device__ unsigned long long g_auto_calls=0;
template<int mode,bool move> __global__ void mrt(double*a,Grid g){
 int i=blockIdx.x*BS+threadIdx.x;
 bool solid=g.solid[i];
 if(__all_sync(0xffffffff,solid))return;
 double f[19],m[4],E[19];
 #pragma unroll
 for(int q=0;q<19;q++){
  double v=.03125;
  if(!solid){
   if constexpr(move){
    int x=i%g.L,j=i-cx(q)-g.L*(cy(q)+g.h*cz(q))+(x<cx(q)?g.L:x-cx(q)>=g.L?-g.L:0);
    v=g.solid[j]?a[i+size_t(q)*g.N]:a[j+size_t(opp(q))*g.N];
   }else v=a[i+size_t(q)*g.N];
  }
  f[q]=v;
 }
 direct(f,m);
 double u=m[1]/m[0]+.62*2.e-6,v=m[2]/m[0],w=m[3]/m[0];
 double base=1.-1.5*(u*u+v*v+w*w),rho=m[0]/36.;
 E[0]=12*rho*base;
 #pragma unroll
 for(int q=1;q<19;q+=2){
  double z=cx(q)*u+cy(q)*v+cz(q)*w;
  double t=base+4.5*z*z,k=q<=6?2*rho:rho;
  E[q]=k*(t+3*z);E[q+1]=k*(t-3*z);
 }
 double y[19];
 if constexpr(mode==15||mode==16||mode==17){ double d[19]; for(int q=0;q<19;q++)d[q]=E[q]-f[q]; bool ok=true; tc_collision<mode==15?0:mode==16?1:2>(d,y,ok); if(!ok){atomicAdd(g.bad,1ull); factored(d,y);} }else if constexpr(mode==18){ double d[19]; for(int q=0;q<19;q++)d[q]=E[q]-f[q]; bool ok=true; tc_collision<2,4>(d,y,ok); if(!ok){atomicAdd(g.bad,1ull); factored(d,y);} }else if constexpr(mode==19){ double d[19]; for(int q=0;q<19;q++)d[q]=E[q]-f[q]; bool ok=true; tc_collision<2,2>(d,y,ok); if(!ok){atomicAdd(g.bad,1ull); factored(d,y);} }else if constexpr(mode==20){ double d[19]; for(int q=0;q<19;q++)d[q]=E[q]-f[q]; bool ok=true; tc_collision<3,4>(d,y,ok); if(!ok){atomicAdd(g.bad,1ull); factored(d,y);} }else if constexpr(mode==21){ double d[19]; for(int q=0;q<19;q++)d[q]=E[q]-f[q]; bool ok=true; tc_collision_adaptive<2,4,1>(d,y,ok); if(!ok){atomicAdd(g.bad,1ull); factored(d,y);} }else if constexpr(mode==22){ double d[19]; for(int q=0;q<19;q++)d[q]=E[q]-f[q]; bool ok=true; tc_collision_adaptive<2,4,2>(d,y,ok); if(!ok){atomicAdd(g.bad,1ull); factored(d,y);} }else if constexpr(mode==23||mode==24||mode==25){ double d[19]; for(int q=0;q<19;q++)d[q]=E[q]-f[q]; bool ok=true; tc_collision_auto_bf16<mode-22>(d,y,ok,&g_auto_terms,&g_auto_calls); }else if constexpr(mode==13||mode==14){
  float z[3][19];
  for(int q=0;q<19;q++){
   double d=E[q]-f[q];
   for(int k=0;k<3;k++){
    z[k][q]=__bfloat162float(__double2bfloat16(d));
    d-=double(z[k][q]);
   }
  }
  double a[19]={};
  for(int k=0;k<(mode==13?2:3);k++){
   float t[19];factored(z[k],t);
   for(int q=0;q<19;q++)a[q]+=double(t[q]);
  }
  for(int q=0;q<19;q++)y[q]=a[q];
 }else if constexpr(mode<=1){
  #pragma unroll
  for(int q=0;q<19;q++)E[q]-=f[q];
  if constexpr(mode==0){
   #pragma unroll
   for(int j=0;j<19;j++){
    double s=0;
    #pragma unroll
    for(int q=0;q<19;q++)if(entry(j,q))s+=entry(j,q)*E[q];
    y[j]=s;
   }
  }else factored(E,y);
 }else{
  U X[19],Y[19];bool ok=true;
  #pragma unroll
  for(int q=0;q<19;q++){
   bool valid=(unsigned(U(__double_as_longlong(f[q]))>>52)-1016u<6u)&&(unsigned(U(__double_as_longlong(E[q]))>>52)-1016u<6u);
   U z=bits59(E[q])-bits59(f[q]);
   valid&=z+(1ull<<54)<(1ull<<55);
   ok&=valid;X[q]=valid?z:0;
  }
  if constexpr(mode==2)factored(X,Y);
  else if constexpr(mode>=11)twoMod(X,Y);else if constexpr(mode>=7)compact<(mode%2==0)>(X,Y);else mat<(mode==4||mode==6)>(X,Y);
  if constexpr(mode==5||mode==6||mode==9||mode==10||mode==12){
   U ref[19];factored(X,ref);
   for(int j=0;j<19;j++)if(ref[j]!=Y[j])asm("trap;");
  }
  #pragma unroll
  for(int q=0;q<19;q++)y[q]=rounded(I(Y[q]));
  if(!ok&&!solid){
   atomicAdd(g.bad,1ull);
   for(int q=0;q<19;q++)E[q]-=f[q];
   factored(E,y);
  }
 }
 if(solid)return;
 #pragma unroll
 for(int q=0;q<19;q++){
  double val=f[q]+y[q]*(1./31.);
  if constexpr(move){
   int x=i%g.L,j=i+cx(q)+g.L*(cy(q)+g.h*cz(q))+(x+cx(q)<0?g.L:x+cx(q)>=g.L?-g.L:0);
   if(g.solid[j])a[i+size_t(opp(q))*g.N]=val;
   else a[j+size_t(q)*g.N]=val;
  }else a[i+size_t(opp(q))*g.N]=val;
 }
}
template<int M> void mrtloop(double*a,Grid g,int steps){
 for(int k=0;k<steps;k+=2){
  mrt<M,true><<<g.N/BS,BS>>>(a,g);mrt<M,false><<<g.N/BS,BS>>>(a,g);
 }
}
int main(int argc,char**argv){
 if(argc<5){puts("mrt H steps mode reps [out.bin]");return 1;}
 int h=atoi(argv[1]),s=atoi(argv[2]),m=atoi(argv[3]),r=atoi(argv[4]);
 if(h<16||h%16||h>256||s<2||s%2||m<0||m>25||r<1||r%2==0)return 1;
 int N=3*h*h*h;size_t avail,total;CK(cudaMemGetInfo(&avail,&total));
 if(153ull*N+900ull*1024*1024>avail){puts("memory guard");return 4;}
 Grid g{h,3*h,N,mem<unsigned char>(N),mem<U>(1)};
double*a=mem<double>(19ull*N);
  U zero=0;CK(cudaMemcpyToSymbol(g_auto_terms,&zero,sizeof(zero)));
  U zero2=0;CK(cudaMemcpyToSymbol(g_auto_calls,&zero2,sizeof(zero2)));
  std::vector<double> times;
 for(int j=-1;j<r;j++){
  start64<<<N/BS,BS>>>(a,g);CK(cudaMemset(g.bad,0,8));CK(cudaDeviceSynchronize());
  auto t=std::chrono::steady_clock::now();
  int k=j<0?6:s;
  switch(m){case 0:mrtloop<0>(a,g,k);break;case 1:mrtloop<1>(a,g,k);break;case 2:mrtloop<2>(a,g,k);break;case 3:mrtloop<3>(a,g,k);break;case 4:mrtloop<4>(a,g,k);break;case 5:mrtloop<5>(a,g,k);break;case 7:mrtloop<7>(a,g,k);break;case 8:mrtloop<8>(a,g,k);break;case 9:mrtloop<9>(a,g,k);break;case 11:mrtloop<11>(a,g,k);break;case 13:mrtloop<13>(a,g,k);break;case 15:mrtloop<15>(a,g,k);break;case 17:mrtloop<17>(a,g,k);break;case 18:mrtloop<18>(a,g,k);break;case 19:mrtloop<19>(a,g,k);break;case 20:mrtloop<20>(a,g,k);break;case 21:mrtloop<21>(a,g,k);break;case 22:mrtloop<22>(a,g,k);break;case 23:mrtloop<23>(a,g,k);break;case 24:mrtloop<24>(a,g,k);break;case 25:mrtloop<25>(a,g,k);break;case 16:mrtloop<16>(a,g,k);break;case 14:mrtloop<14>(a,g,k);break;case 12:mrtloop<12>(a,g,k);break;case 10:mrtloop<10>(a,g,k);break;case 6:mrtloop<6>(a,g,k);break;}
  CK(cudaDeviceSynchronize());
  if(j>=0)times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/s);
 }
 U bad;CK(cudaMemcpy(&bad,g.bad,8,cudaMemcpyDeviceToHost));
  U auto_terms;CK(cudaMemcpyFromSymbol(&auto_terms,g_auto_terms,sizeof(auto_terms)));
  U auto_calls;CK(cudaMemcpyFromSymbol(&auto_calls,g_auto_calls,sizeof(auto_calls)));
 FILE*out=argc>5?fopen(argv[5],"wb"):nullptr;if(argc>5&&!out)return 5;
 int chunk=std::min(N,262144);auto p=mem<double4>(chunk);std::vector<double4> host(chunk);
 double mass=0,u=0,e=0;int cnt=0,back=0;
 for(int off=0;off<N;off+=chunk){
  int len=std::min(N-off,chunk);
  read64<<<len/BS,BS>>>(a,g,p,off);CK(cudaMemcpy(host.data(),p,len*sizeof(double4),cudaMemcpyDeviceToHost));
  if(out&&fwrite(host.data(),32,len,out)!=len)return 5;
  for(int j=0;j<len;j++){auto v=host[j];if(v.x!=0){cnt++;mass+=v.x;u+=v.y;e+=v.z*v.z+v.w*v.w;back+=v.y<0;}}
 }
 if(out)fclose(out);
 double avg_terms=auto_calls>0?(double)auto_terms/(double)auto_calls:0.;
  std::sort(times.begin(),times.end());
 printf("h=%d steps=%d mode=%d ms=%.6f min=%.6f max=%.6f fluid=%d drift=%.12g ux=%.13g transverse=%.12g reverse=%d fallback=%llu terms=%llu avg_terms=%.4f\n",h,s,m,times[r/2],times.front(),times.back(),cnt,mass/cnt-1,u/cnt,sqrt(e/cnt),back,bad,auto_terms,avg_terms);
 int rc=!std::isfinite(mass+u+e)||fabs(mass/cnt-1)>.005?6:0;
  if(m>=15&&m<=25&&bad>0)rc=7;
  return rc;
}













