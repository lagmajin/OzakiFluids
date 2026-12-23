// Integer numerator C=31 M^-1 S M. Conserved components use the
// second-order rate on a shifted equilibrium for consistent forcing.
__host__ __device__ constexpr int entry(int i,int q){
 if(i>=19||q>=19)return 0;
 int s=i==q?50:0;
 if(q<7)return s;
 if(i==0)return -16;
 int t=cx(i)*cx(q)+cy(i)*cy(q)+cz(i)*cz(q);
 if(i<7)return t?8+4*t:0;
 return s+((i-7)/4==(q-7)/4?-4-2*t:0);
}
template<class R> __device__ void factored(R*x,R*y){
 #pragma unroll
 for(int i=0;i<19;i++)y[i]=50*x[i];
 #pragma unroll
 for(int p=0;p<3;p++){
  int q=7+4*p,a=p==2?3:1,b=p==0?3:5;
  R ab=x[q]+x[q+1],cd=x[q+2]+x[q+3];
  R r=x[q]-x[q+1],s=x[q+2]-x[q+3],Q=ab+cd;
  y[0]-=16*Q;
  y[a]+=8*Q+4*(r+s);y[a+1]+=8*Q-4*(r+s);
  y[b]+=8*Q+4*(r-s);y[b+1]+=8*Q-4*(r-s);
  y[q]-=4*(Q+r);y[q+1]-=4*(Q-r);
  y[q+2]-=4*(Q+s);y[q+3]-=4*(Q-s);
 }
}
__device__ unsigned col4(int j,int k){
 unsigned v=0;
 #pragma unroll
 for(int l=0;l<4;l++)v|=(unsigned(entry(j,k+l))&255u)<<(8*l);
 return v;
}
template<int d>struct Mod;
template<>struct Mod<0>{static constexpr int p=256,inv=225;static constexpr U q=53678731076669985ull;};
template<>struct Mod<1>{static constexpr int p=255,inv=83;static constexpr U q=53889235904421632ull;};
template<>struct Mod<2>{static constexpr int p=253,inv=180;static constexpr U q=54315237769278720ull;};
template<>struct Mod<3>{static constexpr int p=251,inv=158;static constexpr U q=54748028508476160ull;};
template<>struct Mod<4>{static constexpr int p=247,inv=68;static constexpr U q=55634636257601280ull;};
template<>struct Mod<5>{static constexpr int p=241,inv=132;static constexpr U q=57019730936213760ull;};
template<>struct Mod<6>{static constexpr int p=239,inv=33;static constexpr U q=57496883496349440ull;};
template<>struct Mod<7>{static constexpr int p=233,inv=115;static constexpr U q=58977489938315520ull;};
constexpr U allM=13741755155627516160ull;
template<int d> __device__ int center(I a){
 constexpr int p=Mod<d>::p;
 int t=int(a%p);return t>=((p+1)/2)?t-p:t<-(p/2)?t+p:t;
}
template<bool crt,int d> __device__ unsigned quad(U*x){
 unsigned z=0;
 #pragma unroll
 for(int l=0;l<4;l++){
  unsigned v;
  if constexpr(crt)v=unsigned(center<d>(I(x[l])));
  else v=unsigned(x[l]>>(8*d))^(d==6?0:128);
  z|=(v&255u)<<(8*l);
 }
 return z;
}
// Aggregate the CRT in Z/(2^64) and recover the nearest multiple of M.
template<bool crt,int d> __device__ __forceinline__ void passM(U (*x)[21],int row,int l,int g,U (&acc)[3][4],float (&frac)[3][4]){
 unsigned a0=quad<crt,d>(&x[row][4*l]),a1=quad<crt,d>(&x[row+8][4*l]);
 unsigned a2=l?0:quad<crt,d>(&x[row][16]),a3=l?0:quad<crt,d>(&x[row+8][16]);
 #pragma unroll
 for(int k=0;k<3;k++){
  int v[4];unsigned b0=col4(8*k+g,4*l),b1=col4(8*k+g,16+4*l);
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
    :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  #pragma unroll
  for(int j=0;j<4;j++){
   if constexpr(crt){
    int t=(v[j]*Mod<d>::inv)%Mod<d>::p;
    acc[k][j]+=U(t)*Mod<d>::q;frac[k][j]+=float(t)*(1.f/Mod<d>::p);
   }else{
    int i=8*k+2*l+(j%2);
    int bias=i==0?-142:i<=6?114:34;
    acc[k][j]=(acc[k][j]<<8)+U(v[j]+(d==6?0:128*bias));
   }
  }
 }
 if constexpr(d>0)passM<crt,d-1>(x,row,l,g,acc,frac);
}
template<bool crt> __device__ void mat(U*x,U*y){
 __shared__ U sm[BS][21];
 int id=threadIdx.x,l=id%4,g=id%32/4;
 #pragma unroll
 for(int q=0;q<19;q++)sm[id][q]=x[q];
 sm[id][19]=0;__syncwarp();
 #pragma unroll 1
 for(int h=0;h<32;h+=16){
  int row=id/32*32+h+g;
  U acc[3][4]={};float frac[3][4]={};
  passM<crt,crt?7:6>(sm,row,l,g,acc,frac);
  __syncwarp();
  #pragma unroll
  for(int k=0;k<3;k++){
   #pragma unroll
   for(int j=0;j<4;j++){
    int col=k*8+l*2+j%2;
    U z=acc[k][j];if constexpr(crt)z-=U(__float2int_rn(frac[k][j]))*allM;
    if(col<19)sm[row+8*(j/2)][col]=z;
   }
  }
  __syncwarp();
 }
 #pragma unroll
 for(int i=0;i<19;i++)y[i]=sm[id][i];
}
