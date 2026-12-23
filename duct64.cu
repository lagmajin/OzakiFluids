#define NO_DUCT_MAIN
#include "duct.cu"
#undef NO_DUCT_MAIN
using I=long long;
using U=unsigned long long;
constexpr int BS=128;
__device__ double equilibrium(int q,double rho,double x,double y,double z){
 double v=cx(q)*x+cy(q)*y+cz(q)*z;
 return (q==0?1./3:q<=6?1./18:1./36)*rho*(1.+3*v+4.5*v*v-1.5*(x*x+y*y+z*z));
}
__global__ void start64(double*a,Grid g){
 int i=blockIdx.x*BS+threadIdx.x;
 g.solid[i]=wall(i,g);
 #pragma unroll
 for(int q=0;q<19;q++)a[size_t(opp(q))*g.N+i]=equilibrium(q,1,.04,0,0);
}
__device__ U fixed64(double v){
 return __double2ull_rn(v*0x1p59);
}
__device__ double rounded(I v){return __ll2double_rn(v)*0x1p-59;}
__device__ void direct(double*f,double*m){
 #pragma unroll
 for(int j=0;j<4;j++){
  double s=0;
  #pragma unroll
  for(int q=0;q<19;q++)s+=coef(j,q)*f[q];
  m[j]=s;
 }
}
__device__ void exact64(double*f,double*m){
 #pragma unroll
 for(int j=0;j<4;j++){
  U s=0;
  #pragma unroll
  for(int q=0;q<19;q++)s+=fixed64(f[q])*U(coef(j,q));
  m[j]=rounded(s);
 }
}
__device__ unsigned digit(U* ptr,int d){
 unsigned a=0;
 #pragma unroll
 for(int l=0;l<4;l++)a|=unsigned((ptr[l]>>(8*d))&255)<<(8*l);
 return a^0x80808080u;
}
__device__ void tensor64(double*f,double*m){
 __shared__ U scratch[BS][20];
 int lane=threadIdx.x%32,base=threadIdx.x-lane,group=lane/4,l=lane%4;
 #pragma unroll
 for(int q=0;q<19;q++)scratch[threadIdx.x][q]=fixed64(f[q]);
 scratch[threadIdx.x][19]=0;
 __syncwarp();
 unsigned b0=weights(group%4,4*l),b1=weights(group%4,16+4*l);
 #pragma unroll
 for(int halfwarp=0;halfwarp<32;halfwarp+=16){
  int row=base+halfwarp+group;
  U acc[4]={};
  #pragma unroll
  for(int d=7;d>=0;d--){
   unsigned a0=digit(&scratch[row][4*l],d),a1=digit(&scratch[row+8][4*l],d);
   unsigned a2=l?0:digit(&scratch[row][16],d),a3=l?0:digit(&scratch[row+8][16],d);
   int v[4];
   asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
    :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
   #pragma unroll
   for(int j=0;j<4;j++)acc[j]=(acc[j]<<8)+U(I(v[j]+((l==0&&!(j&1))?19*128:0)));
  }
  __syncwarp();
  if(l<2){
   #pragma unroll
   for(int j=0;j<4;j++)scratch[row+8*(j/2)][2*l+(j&1)]=acc[j];
  }
  __syncwarp();
 }
 #pragma unroll
 for(int j=0;j<4;j++)m[j]=rounded(I(scratch[threadIdx.x][j]));
}
#include "pair64.cuh"
template<int mode,bool move> __global__ void update(double*a,Grid g){
 int i=blockIdx.x*BS+threadIdx.x;
 bool solid=g.solid[i];
 if(__all_sync(0xffffffff,solid))return;
 double f[19],m[4];
 bool ok=true;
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
  if constexpr(mode>=11)ok&=unsigned(U(__double_as_longlong(v))>>52)-1016u<6u;
  else ok&=v>=.0078125&&v<.5;
  if constexpr(mode==9||mode==10)if(q>=1&&q<=16)ok&=v>=.015625&&v<.25;
 }
 if constexpr(mode==0||mode==4)direct(f,m);
 else{
  if constexpr(mode==13){
   #pragma unroll
   for(int j=0;j<4;j++){
    U sum=0;
    #pragma unroll
    for(int q=0;q<19;q++)sum+=U(coef(j,q))*bits59(f[q]);
    m[j]=rounded(sum);
   }
  }else if constexpr(mode==1||mode==6)exact64(f,m);else if constexpr(mode>=7)pairMMA<(mode==9||mode==10),(mode>=11)>(f,m);else tensor64(f,m);
  if(!ok){atomicAdd(g.bad,1ull);direct(f,m);}
  if constexpr(mode==3||mode==8||mode==10||mode==12){
   double ref[4];exact64(f,ref);
   for(int j=0;j<4;j++)if(ok&&ref[j]!=m[j])asm("trap;");
  }
 }
 if(solid)return;
 double u=m[1]/m[0]+.62*2.e-6,v=m[2]/m[0],w=m[3]/m[0];
 if constexpr(mode>=4){
  double base=1.-1.5*(u*u+v*v+w*w);
  double a=m[0]*(1./(.62*36.)),b=1.-1./.62;
  f[0]=f[0]*b+(12*a)*base;
  #pragma unroll
  for(int q=1;q<19;q+=2){
   double x=cx(q)*u+cy(q)*v+cz(q)*w;
   double t=base+4.5*x*x,k=q<=6?2*a:a;
   f[q]=f[q]*b+k*(t+3*x);
   f[q+1]=f[q+1]*b+k*(t-3*x);
  }
 }
 #pragma unroll
 for(int q=0;q<19;q++){
  double val=mode>=4?f[q]:f[q]+(equilibrium(q,m[0],u,v,w)-f[q])*(1./.62);
  if constexpr(move){
   int x=i%g.L,j=i+cx(q)+g.L*(cy(q)+g.h*cz(q))+(x+cx(q)<0?g.L:x+cx(q)>=g.L?-g.L:0);
   if(g.solid[j])a[i+size_t(opp(q))*g.N]=val;
   else a[j+size_t(q)*g.N]=val;
  }else a[i+size_t(opp(q))*g.N]=val;
 }
}
__global__ void read64(double*a,Grid g,double4*out,int off){
 int j=blockIdx.x*BS+threadIdx.x,i=j+off;
 if(g.solid[i]){out[j]={};return;}
 double f[19],m[4];
 for(int q=0;q<19;q++)f[q]=a[size_t(opp(q))*g.N+i];
 direct(f,m);out[j]=make_double4(m[0],m[1]/m[0],m[2]/m[0],m[3]/m[0]);
}
template<int M> void loop64(double*a,Grid g,int steps){
 for(int k=0;k<steps;k+=2){
  update<M,true><<<g.N/BS,BS>>>(a,g);update<M,false><<<g.N/BS,BS>>>(a,g);
 }
}
int main(int argc,char**argv){
 if(argc<5){puts("duct64 H steps mode reps [out.bin]");return 1;}
 int h=atoi(argv[1]),s=atoi(argv[2]),m=atoi(argv[3]),r=atoi(argv[4]);
 if(h<16||h%16||h>256||s<2||s%2||m<0||m>13||r<1||r%2==0)return 1;
 int N=3*h*h*h;size_t avail,total;CK(cudaMemGetInfo(&avail,&total));
 if(153ull*N+900ull*1024*1024>avail){puts("memory guard");return 4;}
 Grid g{h,3*h,N,mem<unsigned char>(N),mem<U>(1)};
 double*a=mem<double>(19ull*N);
 std::vector<double> times;
 for(int j=-1;j<r;j++){
  start64<<<N/BS,BS>>>(a,g);CK(cudaMemset(g.bad,0,8));CK(cudaDeviceSynchronize());
  auto t=std::chrono::steady_clock::now();
  int k=j<0?6:s;
  switch(m){case 0:loop64<0>(a,g,k);break;case 1:loop64<1>(a,g,k);break;case 2:loop64<2>(a,g,k);break;case 4:loop64<4>(a,g,k);break;case 5:loop64<5>(a,g,k);break;case 7:loop64<7>(a,g,k);break;case 9:loop64<9>(a,g,k);break;case 11:loop64<11>(a,g,k);break;case 13:loop64<13>(a,g,k);break;case 12:loop64<12>(a,g,k);break;case 10:loop64<10>(a,g,k);break;case 8:loop64<8>(a,g,k);break;case 6:loop64<6>(a,g,k);break;case 3:loop64<3>(a,g,k);}
  CK(cudaDeviceSynchronize());
  if(j>=0)times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/s);
 }
 U bad;CK(cudaMemcpy(&bad,g.bad,8,cudaMemcpyDeviceToHost));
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
 std::sort(times.begin(),times.end());
 printf("h=%d steps=%d mode=%d ms=%.6f min=%.6f max=%.6f fluid=%d drift=%.12g ux=%.13g transverse=%.12g reverse=%d fallback=%llu\n",h,s,m,times[r/2],times.front(),times.back(),cnt,mass/cnt-1,u/cnt,sqrt(e/cnt),back,bad);
 return !std::isfinite(mass+u+e)||fabs(mass/cnt-1)>.005?6:0;
}







