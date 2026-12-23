// Each plane contributes Q, r, s. Eight columns fit; recover s_yz locally.
template<bool crt,int d> __device__ __forceinline__ void compactPass(U (*a)[13],int row,int l,int g,U*acc,float*frac){
 unsigned x=l==3?0:quad<crt,d>(&a[row][4*l]);
 unsigned y=l==3?0:quad<crt,d>(&a[row+8][4*l]);
 unsigned b=l!=g/3?0:g%3==0?0x01010101:g%3==1?0x0000ff01:0xff010000;
 int v[4];
 asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
    :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(x),"r"(y),"r"(b));
 #pragma unroll
 for(int j=0;j<4;j++){
  if constexpr(crt){
   int t=(v[j]*Mod<d>::inv)%Mod<d>::p;
   acc[j]+=U(t)*Mod<d>::q;frac[j]+=float(t)*(1.f/Mod<d>::p);
  }else acc[j]=(acc[j]<<8)+U(v[j]+(d!=6&&(2*l+j%2)%3==0?512:0));
 }
 if constexpr(d>0)compactPass<crt,d-1>(a,row,l,g,acc,frac);
}
template<bool crt> __device__ void compact(U*x,U*y){
 __shared__ U sm[BS][13];
 int id=threadIdx.x,l=id%4,g=id%32/4;
 #pragma unroll
 for(int q=0;q<12;q++)sm[id][q]=x[7+q];
 __syncwarp();
 #pragma unroll
 for(int h=0;h<32;h+=16){
  int row=id/32*32+h+g;
  U acc[4]={};float frac[4]={};
  compactPass<crt,crt?7:6>(sm,row,l,g,acc,frac);
  __syncwarp();
  #pragma unroll
  for(int j=0;j<4;j++){
   U z=acc[j];if constexpr(crt)z-=U(__float2int_rn(frac[j]))*allM;
   sm[row+8*(j/2)][2*l+j%2]=z;
  }
  __syncwarp();
 }
 #pragma unroll
 for(int i=0;i<19;i++)y[i]=50*x[i];
 #pragma unroll
 for(int p=0;p<3;p++){
  int q=7+4*p,a=p==2?3:1,b=p==0?3:5;
  U Q=sm[id][3*p],r=sm[id][3*p+1],s=p==2?x[17]-x[18]:sm[id][3*p+2];
  y[0]-=16*Q;
  y[a]+=8*Q+4*(r+s);y[a+1]+=8*Q-4*(r+s);
  y[b]+=8*Q+4*(r-s);y[b+1]+=8*Q-4*(r-s);
  y[q]-=4*(Q+r);y[q+1]-=4*(Q-r);
  y[q+2]-=4*(Q+s);y[q+3]-=4*(Q-s);
 }
}
