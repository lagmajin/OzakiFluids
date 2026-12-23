#define main previous_duct_main
#include "duct64.cu"
#undef main
#include "mrt.cuh"
#include "twomod.cuh"
#include "fused.cuh"
#include "paircollision.cuh"
constexpr I ONE=1ll<<59;
__device__ I divRN(I a,int b){return (a+(a<0?-b/2:b/2))/b;}
// Signed product rounded to Q59, ties toward positive infinity.
__device__ I mulQ(I a,I b){
 U lo=U(a)*U(b),hi=U(__mul64hi(a,b));
 return I(((hi<<5)|(lo>>59))+((lo>>58)&1));
}
__global__ void recode(double*a,int n,bool decode,bool cache){
 int i=blockIdx.x*BS+threadIdx.x;
 for(int q=0;q<19;q++){
  double &v=a[size_t(q)*n+i];
  U z=decode?U(__double_as_longlong(v)):bits59(v);
  if(cache&&q>=7)z=decode?(z&0x00ffffffffffffffull):(z|(U(red255(int(z&8191)))<<56));
  v=decode?rounded(I(z)):__longlong_as_double(I(z));
 }
}
// One 64-bit rest population, 18 populations in 4+2+1 byte planes.
// N is a multiple of 256. Every plane starts aligned.
__device__ void put56(double* a,int N,int i,int q,U value){
 if(!q){a[i]=__longlong_as_double(I(value));return;}
 size_t t=size_t(q-1)*N+i;
 unsigned char* p=reinterpret_cast<unsigned char*>(a+N);
 reinterpret_cast<unsigned*>(p)[t]=unsigned(value);
 reinterpret_cast<unsigned short*>(p+72ull*N)[t]=static_cast<unsigned short>(value>>32);
 p[108ull*N+t]=static_cast<unsigned char>(value>>48);
}
__device__ U get56(double* a,int N,int i,int q){
 if(!q)return U(__double_as_longlong(a[i]));
 size_t t=size_t(q-1)*N+i;
 unsigned char* p=reinterpret_cast<unsigned char*>(a+N);
 return U(reinterpret_cast<unsigned*>(p)[t])|(U(reinterpret_cast<unsigned short*>(p+72ull*N)[t])<<32)|(U(p[108ull*N+t])<<48);
}
__global__ void init56(double*a,Grid g){
 int i=blockIdx.x*BS+threadIdx.x;
 g.solid[i]=wall(i,g);
 for(int q=0;q<19;q++)put56(a,g.N,i,opp(q),bits59(equilibrium(q,1,.04,0,0)));
}
__global__ void read56(double*a,Grid g,double4*out,int off){
 int j=blockIdx.x*BS+threadIdx.x,i=j+off;
 if(g.solid[i]){out[j]={};return;}
 double f[19],m[4];
 for(int q=0;q<19;q++)f[q]=rounded(I(get56(a,g.N,i,opp(q))));
 direct(f,m);out[j]=make_double4(m[0],m[1]/m[0],m[2]/m[0],m[3]/m[0]);
}
template<int M,bool move> __global__ void stepQ(double*a,Grid g){
 int i=blockIdx.x*BS+threadIdx.x;
 bool solid=g.solid[i];if(__all_sync(0xffffffff,solid))return;
 U F[19],X[19],Y[19];[[maybe_unused]] double f[19];double m[4];unsigned res[12]={};
 #pragma unroll
 for(int q=0;q<19;q++){
  double t=M>=14?__longlong_as_double(ONE/32):.03125;
  if(!solid){
   if constexpr(move){
    int x=i%g.L,j=i-cx(q)-g.L*(cy(q)+g.h*cz(q))+(x<cx(q)?g.L:x-cx(q)>=g.L?-g.L:0);
    t=__longlong_as_double(I(g.solid[j]?get56(a,g.N,i,q):get56(a,g.N,j,opp(q))));
   }else t=__longlong_as_double(I(get56(a,g.N,i,q)));
  }
  if constexpr(M<14)f[q]=t;F[q]=M>=14?U(__double_as_longlong(t)):bits59(t);
  if constexpr(M==21)if(q>=7){
    res[q-7]=unsigned(F[q]>>56);F[q]&=0x00ffffffffffffffull;
  }
 }
 if constexpr(M>=14){
  #pragma unroll
  for(int j=0;j<4;j++){
   U s=0;
   #pragma unroll
   for(int q=0;q<19;q++)s+=F[q]*U(coef(j,q));
   m[j]=rounded(I(s));
  }
 }else direct(f,m);
 double u=m[1]/m[0]+.62*2.e-6,v=m[2]/m[0],w=m[3]/m[0];
 bool valid=m[0]>.75&&m[0]<1.25&&fabs(u)+fabs(v)+fabs(w)<.35;
 if constexpr(M==16||M==18){
  I x=__double2ll_rn(u*0x1p59),y=__double2ll_rn(v*0x1p59),z=__double2ll_rn(w*0x1p59);
  I base=ONE-divRN(3*(mulQ(x,x)+mulQ(y,y)+mulQ(z,z)),2);
  I den=__double2ll_rn(m[0]*0x1p59);
  #pragma unroll
  for(int q=0;q<19;q++){
   I t=cx(q)*x+cy(q)*y+cz(q)*z;
   I e=divRN(mulQ(den,base+3*t+divRN(9*mulQ(t,t),2)),q==0?3:q<=6?18:36);
   X[q]=U(e)-F[q];
  }
 }else{
  double base=1.-1.5*(u*u+v*v+w*w),rho=m[0]/36.;
  double E[19];E[0]=12*rho*base;
  #pragma unroll
  for(int q=1;q<19;q+=2){
   double z=cx(q)*u+cy(q)*v+cz(q)*w;
   double t=base+4.5*z*z,k=q<=6?2*rho:rho;
   E[q]=k*(t+3*z);E[q+1]=k*(t-3*z);
  }
  #pragma unroll
  for(int q=0;q<19;q++){
   valid&=E[q]>=.0078125&&E[q]<.5;
   if constexpr(M<14)valid&=f[q]>=.0078125&&f[q]<.5;
   X[q]=bits59(E[q])-F[q];
   if constexpr(M==21||M==22)if(q>=7){
    int e=int(bits59(E[q])&8191),lo=int(F[q]&8191);
    int carry=(e-lo+4096)>>13;
    int r=M==21?int((res[q-7]^128u))-128:red255(lo);
    res[q-7]=unsigned(red255(red255(e)-r-32*carry));
   }
  }
 }
 #pragma unroll
 for(int q=0;q<19;q++)valid&=(X[q]+(1ull<<54)<(1ull<<55));
 if(!valid&&!solid)atomicAdd(g.bad,1ull);
 if constexpr(M==24)factored(X,Y);else if constexpr(M>=20)pairCollision<(M==21||M==22),true>(X,Y,res);else if constexpr(M==19)pairCollision<false>(X,Y,nullptr);else if constexpr(M==17)factored(X,Y);else if constexpr(M==11)twoMod(X,Y);else fused<(M>=15)>(X,Y);
 if(solid)return;
 #pragma unroll
 for(int q=0;q<19;q++){
  double val;
  if constexpr(M>=14){
   I next=I(F[q])+divRN(I(Y[q]*((M==15||M==16)?2ull:1ull)),31);
   if(next<ONE/128||next>=(q?ONE/8:ONE/2))atomicAdd(g.bad,1ull);
   if constexpr(M==21)if(q>=7){
    if(U(next)>0x00ffffffffffffffull)atomicAdd(g.bad,1ull);
    next=I(U(next)|(U(red255(int(next&8191)))<<56));
   }
   val=__longlong_as_double(next);
  }else val=f[q]+rounded(I(Y[q]))*(1./31.);
  if constexpr(move){
   int x=i%g.L,j=i+cx(q)+g.L*(cy(q)+g.h*cz(q))+(x+cx(q)<0?g.L:x+cx(q)>=g.L?-g.L:0);
   if(g.solid[j])put56(a,g.N,i,opp(q),U(__double_as_longlong(val)));
   else put56(a,g.N,j,q,U(__double_as_longlong(val)));
  }else put56(a,g.N,i,opp(q),U(__double_as_longlong(val)));
 }
}
template<int M> void mrtloop(double*a,Grid g,int steps){
 for(int k=0;k<steps;k+=2){
  stepQ<M,true><<<g.N/BS,BS>>>(a,g);stepQ<M,false><<<g.N/BS,BS>>>(a,g);
 }
}
int main(int argc,char**argv){
 if(argc<5){puts("mrt H steps mode reps [out.bin]");return 1;}
 int h=atoi(argv[1]),s=atoi(argv[2]),m=atoi(argv[3]),r=atoi(argv[4]);
 if(h<16||h%16||h>256||s<2||s%2||m<0||(m!=23&&m!=24)||r<1||r%2==0)return 1;
 int N=3*h*h*h;size_t avail,total;CK(cudaMemGetInfo(&avail,&total));
 if(135ull*N+900ull*1024*1024>avail){puts("memory guard");return 4;}
 Grid g{h,3*h,N,mem<unsigned char>(N),mem<U>(1)};
 double*a=mem<double>(134ull*N/8);
 std::vector<double> times;
 for(int j=-1;j<r;j++){
  init56<<<N/BS,BS>>>(a,g);CK(cudaMemset(g.bad,0,8));CK(cudaDeviceSynchronize());
  auto t=std::chrono::steady_clock::now();
  int k=j<0?6:s;
  switch(m){case 23:mrtloop<23>(a,g,k);break;case 24:mrtloop<24>(a,g,k);break;}
  CK(cudaDeviceSynchronize());
  if(j>=0)times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/s);
 }
 U bad;CK(cudaMemcpy(&bad,g.bad,8,cudaMemcpyDeviceToHost));
 if(bad){fprintf(stderr,"range violation %llu\n",bad);return 7;}
 FILE*out=argc>5?fopen(argv[5],"wb"):nullptr;if(argc>5&&!out)return 5;
 int chunk=std::min(N,262144);auto p=mem<double4>(chunk);std::vector<double4> host(chunk);
 double mass=0,u=0,e=0;int cnt=0,back=0;
 for(int off=0;off<N;off+=chunk){
  int len=std::min(N-off,chunk);
  read56<<<len/BS,BS>>>(a,g,p,off);CK(cudaMemcpy(host.data(),p,len*sizeof(double4),cudaMemcpyDeviceToHost));
  if(out&&fwrite(host.data(),32,len,out)!=len)return 5;
  for(int j=0;j<len;j++){auto v=host[j];if(v.x!=0){cnt++;mass+=v.x;u+=v.y;e+=v.z*v.z+v.w*v.w;back+=v.y<0;}}
 }
 if(out)fclose(out);
 std::sort(times.begin(),times.end());
 printf("h=%d steps=%d mode=%d ms=%.6f min=%.6f max=%.6f fluid=%d drift=%.12g ux=%.13g transverse=%.12g reverse=%d invalid=%llu\n",h,s,m,times[r/2],times.front(),times.back(),cnt,mass/cnt-1,u/cnt,sqrt(e/cnt),back,bad);
 return !std::isfinite(mass+u+e)||fabs(mass/cnt-1)>.005?6:0;
}















