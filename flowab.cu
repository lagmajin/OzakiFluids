#define main original_main
#include "flow3.cu"
#undef main
#include "quotient.cuh"
// Each face keeps its previous unprojected increment. A single projected
// Euler step starts AB2 (O(dt^2) starting error).
template<class R> __global__ void ab(Field<R> u,Field<R> dst,Field<R> hist,int n,R dt,R ih,R nu,bool first){
 INDEX;
 int stride[3]={1,n,n*n},coord[3]={i%n,i/n%n,i/(n*n)},plus[3],minus[3];
 #pragma unroll
 for(int d=0;d<3;d++){
  plus[d]=stride[d]*(coord[d]==n-1?1-n:1);
  minus[d]=stride[d]*(coord[d]? -1:n-1);
 }
 #pragma unroll
 for(int c=0;c<3;c++){
  R v=u.a[c][i],flux=0,lap=0;
  #pragma unroll
  for(int d=0;d<3;d++){
   int m=i+minus[d],p=i+plus[d];
   R l=u.a[c][m],r=u.a[c][p];
   flux+=(u.a[d][i]+u.a[d][i+plus[c]])*(v+r)-(u.a[d][m]+u.a[d][d==c?i:m+plus[c]])*(v+l);
   lap+=(l-v)+(r-v);
  }
  R h=dt*ih*(nu*ih*lap-R(.25)*flux);
  dst.a[c][i]=v+(first?h:h+R(.5)*(h-hist.a[c][i]));
  hist.a[c][i]=h;
 }
}
template<class R> __global__ void compare3(Field<R> u,Field<R> ref,double* s,int n){
 INDEX;
 double a=0,b=0;
 for(int d=0;d<3;d++){
  double v=ref.a[d][i],e=double(u.a[d][i])-v;
  a+=e*e;b+=v*v;
 }
 for(int k=16;k;k/=2){a+=__shfl_down_sync(0xffffffff,a,k);b+=__shfl_down_sync(0xffffffff,b,k);}
 if(i%32==0){atomicAdd(s,a);atomicAdd(s+1,b);}
}
template<class R> int bench(int n,int steps,double dt,double nu,int reps,int method){
 using Z=typename std::conditional<sizeof(R)==4,cufftComplex,cufftDoubleComplex>::type;
 if(method==3)return quotient<R>(n,steps,dt,nu,reps,{},false);
 int N=n*n*n,K=n*n*(n/2+1),blocks=N/256;
 size_t free0,total;C(cudaMemGetInfo(&free0,&total));
 size_t need=sizeof(R)*((method==2?13ull:method==1?10ull:7ull)*N+2ull*K);
 if(need+1300ull*1024*1024>free0){fprintf(stderr,"memory guard\n");return 4;}
 cufftHandle fw,bw;F(cufftPlan3d(&fw,n,n,n,sizeof(R)==4?CUFFT_R2C:CUFFT_D2Z));
 F(cufftPlan3d(&bw,n,n,n,sizeof(R)==4?CUFFT_C2R:CUFFT_Z2D));
 Field<R> u{},v{},hist{},ref{};
 for(int d=0;d<3;d++){
  u.a[d]=alloc<R>(N);v.a[d]=alloc<R>(N);
  if(method)hist.a[d]=alloc<R>(N);
  if(method==2)ref.a[d]=alloc<R>(N);
 }
 R* p=alloc<R>(N),*ev=alloc<R>(n);Z* z=alloc<Z>(K);double* sums=alloc<double>(3);
 std::vector<R> eig(n);for(int j=0;j<n;j++)eig[j]=4*pow(sin(tau*j/(2*n)),2);
 C(cudaMemcpy(ev,eig.data(),n*sizeof(R),cudaMemcpyHostToDevice));
 auto projection=[&](Field<R> dst){
  rhs<<<blocks,256>>>(dst,p,n);
  if constexpr(sizeof(R)==4){F(cufftExecR2C(fw,p,z));}else{F(cufftExecD2Z(fw,p,z));}
  poisson<<<(K+255)/256,256>>>(z,ev,n);
  if constexpr(sizeof(R)==4){F(cufftExecC2R(bw,z,p));}else{F(cufftExecZ2D(bw,z,p));}
  project<<<blocks,256>>>(dst,p,n);
  C(cudaGetLastError());
 };
 auto step=[&](int alg,int it){
  if(alg){
   ab<<<blocks,256>>>(u,v,hist,n,R(dt),R(n/tau),R(nu),it==0);
   projection(v);std::swap(u,v);
  }else{
   stage<<<blocks,256>>>(u,v,n,R(dt),R(n/tau),R(nu),false);projection(v);
   stage<<<blocks,256>>>(v,u,n,R(dt),R(n/tau),R(nu),true);projection(u);
  }
 };
 std::vector<double> times[2];
 for(int rep=-1;rep<reps;rep++)for(int j=0;j<(method==2?2:1);j++){
  int alg=method==2?(j^(rep>0?rep%2:0)):method;
  init<<<blocks,256>>>(u,n,3);C(cudaDeviceSynchronize());
  auto start=std::chrono::steady_clock::now();
  for(int it=0;it<(rep<0?2:steps);it++){step(alg,it);C(cudaDeviceSynchronize());}
  if(rep<0)continue;
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/steps;
  times[alg].push_back(ms);
  double a[3];C(cudaMemset(sums,0,sizeof(a)));measure<<<blocks,256>>>(u,sums,n);C(cudaMemcpy(a,sums,sizeof(a),cudaMemcpyDeviceToHost));
  double E=a[0]/(2.*N),div=sqrt(a[1]/N);
  printf("n=%d fp=%d steps=%d dt=%.8g nu=%.8g rep=%d alg=%s ms=%.5f E=%.13g div=%.4g w=%.8g\n",n,int(sizeof(R)*8),steps,dt,nu,rep,alg?"AB2":"Heun",ms,E,div,sqrt(a[2]/N));fflush(stdout);
  if(!std::isfinite(E+div)||E>.126||div>(sizeof(R)==4?1e-4:1e-10))return 6;
  if(method==2&&rep==0){
   if(!alg){for(int d=0;d<3;d++)C(cudaMemcpy(ref.a[d],u.a[d],N*sizeof(R),cudaMemcpyDeviceToDevice));}
   else{
    C(cudaMemset(sums,0,sizeof(a)));compare3<<<blocks,256>>>(u,ref,sums,n);C(cudaMemcpy(a,sums,sizeof(a),cudaMemcpyDeviceToHost));
    printf("relative_velocity_L2=%.10g\n",sqrt(a[0]/a[1]));
   }
  }
 }
 for(auto& t:times)std::sort(t.begin(),t.end());
 if(method==2)printf("median n=%d fp=%d steps=%d Heun=%.5f AB2=%.5f speedup=%.4f\n",n,int(sizeof(R)*8),steps,times[0][reps/2],times[1][reps/2],times[0][reps/2]/times[1][reps/2]);
 F(cufftDestroy(fw));F(cufftDestroy(bw));if(method==1)return quotient<R>(n,steps,dt,nu,reps,u,true);C(cudaDeviceReset());return 0;
}
int main(int argc,char**argv){
 if(argc!=8){puts("flowab N steps dt nu 32|64 odd_reps 0=Heun|1=AB2+verifyQ|2=compare|3=Q");return 1;}
 int n=atoi(argv[1]),s=atoi(argv[2]),b=atoi(argv[5]),r=atoi(argv[6]),m=atoi(argv[7]);
 double dt=atof(argv[3]),nu=atof(argv[4]);
 if(n<16||n%16||n>(m==3?896:512)||s<1||r<1||!(r%2)||m<0||m>3||(b!=32&&b!=64)||!(nu>=0&&dt>0&&nu*dt*n*n/(tau*tau)<.08))return 1;
 return b==32?bench<float>(n,s,dt,nu,r,m):bench<double>(n,s,dt,nu,r,m);
}


