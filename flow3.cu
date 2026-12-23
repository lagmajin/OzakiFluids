#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <vector>
#define C(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
#define F(x) do{int e=(x);if(e){fprintf(stderr,"line %d cuFFT %d\n",__LINE__,e);exit(3);}}while(0)
template<class T>T* alloc(size_t n){T*p; C(cudaMalloc(&p,n*sizeof(T)));return p;}
constexpr double tau=6.283185307179586;
template<class R> struct Field{R *a[3];};
__device__ int shift(int i,int d,int step,int n){
 int s=d==0?1:d==1?n:n*n;
 return i+step*s*((i/s%n)==(step==1?n-1:0)?1-n:1);
}
#define INDEX int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n*n*n)return
template<class R> __global__ void init(Field<R> u,int n,int mode){
 INDEX;
 double h=tau/n,x=(i%n)*h,y=(i/n%n)*h,z=(i/n/n)*h;
 double a=mode==2?1:cos(z);
 u.a[0][i]=sin(x+h/2)*cos(y)*a;
 u.a[1][i]=-cos(x)*sin(y+h/2)*a;
 u.a[2][i]=0;
}
// Normal velocities live on positive faces. Integrate fluxes over each dual cell.
template<class R> __global__ void stage(Field<R> u, Field<R> out,int n,R dt,R ih,R nu,bool correct){
 INDEX;
 #pragma unroll
 for(int c=0;c<3;c++){
  R v=u.a[c][i],flux=0,lap=0;
  int ic=shift(i,c,1,n);
  #pragma unroll
  for(int d=0;d<3;d++){
   int m=shift(i,d,-1,n),p=shift(i,d,1,n);
   R l=u.a[c][m],r=u.a[c][p];
   flux+=(u.a[d][i]+u.a[d][ic])*(v+r)-(u.a[d][m]+u.a[d][shift(m,c,1,n)])*(v+l);
   lap+=(l-v)+(r-v);
  }
  R w=v+dt*ih*(nu*ih*lap-R(.25)*flux);
  out.a[c][i]=correct?R(.5)*(out.a[c][i]+w):w;
 }
}
template<class R> __device__ R divh(Field<R> u,int i,int n){
 R b=0;
 for(int d=0;d<3;d++) b+=u.a[d][i]-u.a[d][shift(i,d,-1,n)];
 return b;
}
template<class R> __global__ void rhs(Field<R> u,R* b,int n){INDEX;b[i]=divh(u,i,n);}
template<class R,class Z> __global__ void poisson(Z* z,const R* ev,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x,k=n/2+1;
 if(i>=k*n*n)return;
 R a=i?-R(1)/(R(n*n*n)*(ev[i%k]+ev[i/k%n]+ev[i/k/n])):0;
 z[i].x*=a;z[i].y*=a;
}
template<class R> __global__ void project(Field<R> u,const R* b,int n){
 INDEX;
 for(int d=0;d<3;d++)u.a[d][i]-=b[shift(i,d,1,n)]-b[i];
}
template<class R> __global__ void measure(Field<R> u,double* sums,int n){
 INDEX;
 double x=u.a[0][i],y=u.a[1][i],z=u.a[2][i],b=divh(u,i,n)*n/tau;
 double t[3]={x*x+y*y+z*z,b*b,z*z};
 for(int j=0;j<3;j++){
  for(int k=16;k;k/=2)t[j]+=__shfl_down_sync(0xffffffff,t[j],k);
  if(threadIdx.x%32==0)atomicAdd(sums+j,t[j]);
 }
}
template<class R> __global__ void curl(Field<R> u,R* w,int n){
 INDEX;
 R q=0;
 for(int d=0;d<3;d++){
  int a=(d+1)%3,b=(d+2)%3;
  R v=(u.a[b][shift(i,a,1,n)]-u.a[b][i])-(u.a[a][shift(i,b,1,n)]-u.a[a][i]);
  q+=v*v;
 }
 w[i]=sqrt(q)*R(n/tau);
}
// Oblique orthographic view of one periodic box. Color and opacity encode curl magnitude.
template<class R> __global__ void render(const R* w, unsigned char* rgb,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 float x=(i%640-319.5f)/410,y=(319.5f-i/640)/410;
 float r=0,g=0,b=0,t=1;
 for(int k=0;k<2*n;k++){
  float s=(k+.5f)/n-1.f,v=.93f*s-.368f*y;
  float X=.866f*x+.5f*v+.5f,Y=-.5f*x+.866f*v+.5f,Z=.368f*s+.93f*y+.5f;
  if(X<0||Y<0||Z<0||X>=1||Y>=1||Z>=1)continue;
  float a=w[(int(Z*n)*n+int(Y*n))*n+int(X*n)];
  float hot=fminf(1.f,fmaxf(0.f,(a-2.f)*.28f));
  float alpha=fminf(1.f,4.f*powf(fmaxf(0.f,a-.95f),2.f)/n);
  r+=t*alpha*(.04f+hot*.95f);g+=t*alpha*(.48f+.34f*hot);b+=t*alpha*(.87f-.75f*hot);
  t*=1-alpha;if(t<.005f)break;
 }
 rgb[3*i]=255*sqrtf(r+.003f*t);rgb[3*i+1]=255*sqrtf(g+.007f*t);rgb[3*i+2]=255*sqrtf(b+.016f*t);
}
template<class R> int run(int n,int steps,double dt,double nu,int mode,int interval){
 constexpr bool fp=sizeof(R)==4;
 using Z=typename std::conditional<fp,cufftComplex,cufftDoubleComplex>::type;
 int N=n*n*n,K=n*n*(n/2+1),blocks=N/256;
 size_t free0,free1,total;C(cudaMemGetInfo(&free0,&total));
 size_t need=sizeof(R)*(7ull*N+2ull*K);
 if(need*1.3+1024ull*1024*1024>free0){fprintf(stderr,"memory guard\n");return 4;}
 cufftHandle fw,bw; F(cufftPlan3d(&fw,n,n,n,fp?CUFFT_R2C:CUFFT_D2Z)); F(cufftPlan3d(&bw,n,n,n,fp?CUFFT_C2R:CUFFT_Z2D));
 Field<R> u,v;
 for(int d=0;d<3;d++){u.a[d]=alloc<R>(N);v.a[d]=alloc<R>(N);}
 R* p=alloc<R>(N),*ev=alloc<R>(n); Z* z=alloc<Z>(K);double* sums=alloc<double>(3);
 std::vector<R> eig(n);for(int j=0;j<n;j++)eig[j]=4*pow(sin(tau*j/(2*n)),2);
 C(cudaMemcpy(ev,eig.data(),n*sizeof(R),cudaMemcpyHostToDevice));
 auto advance=[&](Field<R> src,Field<R> dst,bool corr){
  stage<<<blocks,256>>>(src,dst,n,R(dt),R(n/tau),R(nu),corr);
  rhs<<<blocks,256>>>(dst,p,n);
  if constexpr(sizeof(R)==4){F(cufftExecR2C(fw,p,z));}else{F(cufftExecD2Z(fw,p,z));}
  poisson<<<(K+255)/256,256>>>(z,ev,n);
  if constexpr(sizeof(R)==4){F(cufftExecC2R(bw,z,p));}else{F(cufftExecZ2D(bw,z,p));}
  project<<<blocks,256>>>(dst,p,n);
  C(cudaGetLastError());
 };
 auto step=[&](){advance(u,v,false);advance(v,u,true);};
 init<<<blocks,256>>>(u,n,mode);step();C(cudaDeviceSynchronize());
 init<<<blocks,256>>>(u,n,mode);C(cudaMemGetInfo(&free1,&total));
 printf("n=%d fp=%d mode=%d steps=%d dt=%.9g nu=%g arrays_MiB=%.1f free_delta_MiB=%.1f\n",n,int(sizeof(R)*8),mode,steps,dt,nu,need/1048576.,(double(free0)-free1)/1048576.);
 FILE* file=nullptr;unsigned char *img=nullptr;std::vector<unsigned char> buf(640*640*3);
 if(interval){file=fopen("curl.rgb","wb");if(!file)return 5;img=alloc<unsigned char>(buf.size());}
 double ms=0;
 for(int it=0;it<=steps;it++){
  if(it==0||it==steps||it%std::max(1,steps/5)==0){
   double a[3];C(cudaMemset(sums,0,sizeof(a)));measure<<<blocks,256>>>(u,sums,n);C(cudaMemcpy(a,sums,sizeof(a),cudaMemcpyDeviceToHost));
   double E=a[0]/(2*N),div=sqrt(a[1]/N);
   printf("step=%d t=%.6f E=%.12g divRMS=%.4g wRMS=%.6g",it,it*dt,E,div,sqrt(a[2]/N));
   if(mode==2)printf(" exactE=%.12g",.25*exp(-4*nu*it*dt));
   puts("");fflush(stdout);
   if(!std::isfinite(E+div)||E>0.26||div>(fp?1e-4:1e-10))return 6;
  }
  if(interval&&it%interval==0){
   curl<<<blocks,256>>>(u,p,n);render<<<1600,256>>>(p,img,n);
   C(cudaMemcpy(buf.data(),img,buf.size(),cudaMemcpyDeviceToHost));
   if(fwrite(buf.data(),1,buf.size(),file)!=buf.size())return 7;
  }
  if(it==steps)break;
  C(cudaDeviceSynchronize());auto start=std::chrono::steady_clock::now();
  step();C(cudaDeviceSynchronize());
  ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 }
 printf("mean_ms=%.4f total_step_s=%.4f\n",ms/steps,ms*.001);
 if(file)fclose(file);
 F(cufftDestroy(fw));F(cufftDestroy(bw));C(cudaDeviceReset());return 0;
}
int main(int argc,char** argv){
 if(argc!=8){puts("flow3 N steps dt nu 32|64 2|3 frame_interval");return 1;}
 int n=atoi(argv[1]),steps=atoi(argv[2]),bits=atoi(argv[5]),mode=atoi(argv[6]),k=atoi(argv[7]);
 double dt=atof(argv[3]),nu=atof(argv[4]);
 if(n<16||n>512||n%16||steps<1||!(dt>0&&nu>=0)||k<0||(bits!=32&&bits!=64)||(mode!=2&&mode!=3)||dt*nu*n*n/(tau*tau)>.15)return 1;
 return bits==32?run<float>(n,steps,dt,nu,mode,k):run<double>(n,steps,dt,nu,mode,k);
}

