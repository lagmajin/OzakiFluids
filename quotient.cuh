// Quotient by the translations (n/2,0,n/2), (0,n/2,n/2).
// Coordinates (x mod m,y mod m,x+y+z mod n); m=n/2.
__device__ int idxQ(int x,int y,int z,int m,int n){
 return (x+m)%m+m*((y+m)%m+m*((z+n)%n));
}
__device__ int neighborQ(int i,int c,int dir,int m,int n){
 return idxQ(i%m+dir*(c==0),i/m%m+dir*(c==1),i/(m*m)+dir,m,n);
}
#define QINDEX int i=blockIdx.x*blockDim.x+threadIdx.x,m=n/2
template<class R> __global__ void initQ(Field<R> u,int n){
 QINDEX;
 double h=tau/n,x=(i%m)*h,y=(i/m%m)*h,z=((i/(m*m)-i%m-i/m%m+n)%n)*h;
 u.a[0][i]=sin(x+h/2)*cos(y)*cos(z);
 u.a[1][i]=-cos(x)*sin(y+h/2)*cos(z);
 u.a[2][i]=0;
}
template<class R> __global__ void stepQ(Field<R> u,Field<R> dst,Field<R> hist,int n,R dt,R ih,R nu,bool first){
 QINDEX;
 int a=i%m,b=i/m%m,t=i/(m*m);
 #pragma unroll
 for(int c=0;c<3;c++){
  R v=u.a[c][i],flux=0,lap=0;
  int ic=neighborQ(i,c,1,m,n);
  #pragma unroll
  for(int d=0;d<3;d++){
   int l=neighborQ(i,d,-1,m,n),r=neighborQ(i,d,1,m,n);
   int lc=idxQ(a+(c==0)-(d==0),b+(c==1)-(d==1),t,m,n);
   R vl=u.a[c][l],vr=u.a[c][r];
   flux+=(u.a[d][i]+u.a[d][ic])*(v+vr)-(u.a[d][l]+u.a[d][lc])*(v+vl);
   lap+=(vl-v)+(vr-v);
  }
  R h=dt*ih*(nu*ih*lap-R(.25)*flux);
  dst.a[c][i]=v+(first?h:h+R(.5)*(h-hist.a[c][i]));
  hist.a[c][i]=h;
 }
}
template<class R> __global__ void rhsQ(Field<R> u,R* p,int n){
 QINDEX;R s=0;
 for(int d=0;d<3;d++)s+=u.a[d][i]-u.a[d][neighborQ(i,d,-1,m,n)];
 p[i]=s;
}
template<class R> __global__ void projQ(Field<R> u,R* p,int n){
 QINDEX;
 for(int d=0;d<3;d++)u.a[d][i]-=p[neighborQ(i,d,1,m,n)]-p[i];
}
template<class R,class Z> __global__ void spectralQ(Z* z,R* ev,int n){
 QINDEX;int k=m/2+1;
 if(i>=k*m*n)return;
 int t=i/k/m;
 R f=i?-R(1)/(R(m*m*n)*(ev[(2*(i%k)+t)%n]+ev[(2*(i/k%m)+t)%n]+ev[t])):0;
 z[i].x*=f;z[i].y*=f;
}
template<class R> __global__ void checkQ(Field<R> u,Field<R> full,R* p,double* sums,int n,bool verify){
 QINDEX;
 int j=verify?idxQ(i%n,i/n%n,i/(n*n)+i%n+i/n%n,m,n):i;
 double a=0,b=0,v=p[j]*n/tau;
 for(int d=0;d<3;d++){
  double x=u.a[d][j],e=verify?x-full.a[d][i]:0;
  a+=x*x;b+=e*e;
 }
 double s[3]={a,b,v*v};
 for(int d=0;d<3;d++){
  for(int k=16;k;k/=2)s[d]+=__shfl_down_sync(0xffffffff,s[d],k);
  if(i%32==0)atomicAdd(sums+d,s[d]);
 }
}
template<class R> int quotient(int n,int steps,double dt,double nu,int reps,Field<R> full,bool verify){
 using Z=typename std::conditional<sizeof(R)==4,cufftComplex,cufftDoubleComplex>::type;
 int m=n/2,N=m*m*n,K=n*m*(m/2+1),B=N/256;
 size_t free0,total;C(cudaMemGetInfo(&free0,&total));
 size_t bytes=sizeof(R)*(10ull*N+2ull*K);
 if(bytes+1300ull*1024*1024>free0)return 4;
 cufftHandle fw,bw;F(cufftPlan3d(&fw,n,m,m,sizeof(R)==4?CUFFT_R2C:CUFFT_D2Z));
 F(cufftPlan3d(&bw,n,m,m,sizeof(R)==4?CUFFT_C2R:CUFFT_Z2D));
 Field<R> u{},v{},hist{};
 for(int d=0;d<3;d++){u.a[d]=alloc<R>(N);v.a[d]=alloc<R>(N);hist.a[d]=alloc<R>(N);}
 R* p=alloc<R>(N),*ev=alloc<R>(n);Z* z=alloc<Z>(K);double* sums=alloc<double>(3);
 std::vector<R> eig(n);for(int j=0;j<n;j++)eig[j]=4*pow(sin(tau*j/(2*n)),2);
 C(cudaMemcpy(ev,eig.data(),n*sizeof(R),cudaMemcpyHostToDevice));
 std::vector<double> times;
 for(int rep=-1;rep<reps;rep++){
  initQ<<<B,256>>>(u,n);C(cudaDeviceSynchronize());
  auto start=std::chrono::steady_clock::now();
  for(int it=0;it<(rep<0?2:steps);it++){
   stepQ<<<B,256>>>(u,v,hist,n,R(dt),R(n/tau),R(nu),it==0);
   rhsQ<<<B,256>>>(v,p,n);
   if constexpr(sizeof(R)==4){F(cufftExecR2C(fw,p,z));}else{F(cufftExecD2Z(fw,p,z));}
   spectralQ<<<(K+255)/256,256>>>(z,ev,n);
   if constexpr(sizeof(R)==4){F(cufftExecC2R(bw,z,p));}else{F(cufftExecZ2D(bw,z,p));}
   projQ<<<B,256>>>(v,p,n);
   std::swap(u,v);C(cudaDeviceSynchronize());
  }
  if(rep<0)continue;
  times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/steps);
  rhsQ<<<B,256>>>(u,p,n);
  double s[3];C(cudaMemset(sums,0,sizeof(s)));
  checkQ<<<B*(verify?4:1),256>>>(u,full,p,sums,n,verify);
  C(cudaMemcpy(s,sums,sizeof(s),cudaMemcpyDeviceToHost));
  double E=s[0]/(2.*N*(verify?4:1)),div=sqrt(s[2]/(N*(verify?4.:1.))),err=sqrt(s[1]/s[0]);
  printf("Q rep=%d ms=%.5f E=%.12g div=%.5g relative_full_AB2=%g\n",rep,times.back(),E,div,verify?err:-1.);fflush(stdout);
  if(!std::isfinite(E+div+err)||E>.126||div>(sizeof(R)==4?1e-4:1e-10)||err>(sizeof(R)==4?1e-4:1e-10))return 6;
 }
 std::sort(times.begin(),times.end());
 printf("Q median n=%d fp=%d steps=%d dt=%g nu=%g ms=%.5f MiB=%.2f\n",n,int(sizeof(R)*8),steps,dt,nu,times[reps/2],bytes/1048576.);
 F(cufftDestroy(fw));F(cufftDestroy(bw));C(cudaDeviceReset());return 0;
}
