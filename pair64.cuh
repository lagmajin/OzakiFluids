// K=32 holds two independent 16-term sums. Output columns 0..3 and 4..7
// select disjoint halves of K. The last three terms bypass the matrix unit.
__device__ inline U bits59(double x){
 U raw=__double_as_longlong(x);
 unsigned shift=unsigned(raw>>52)-1016u;
 return ((raw&0xfffffffffffffull)|0x10000000000000ull)<<(shift&7);
}
template<bool seven,bool fast=false> __device__ void pairMMA(double*f,double*m){
 __shared__ U sm[BS][17];
 int lane=threadIdx.x%32,base=threadIdx.x-lane,group=lane/4,l=lane%4;
 #pragma unroll
 for(int q=0;q<16;q++)sm[threadIdx.x][q]=seven?__double2ull_rn(f[q+1]*0x1p58):(fast?bits59(f[q]):fixed64(f[q]));
 __syncwarp();
 unsigned b=weights(group%4,4*l+int(seven));
 unsigned b0=group<4?b:0,b1=group>=4?b:0;
 int row=base+group;
 U acc[4]={};
 #pragma unroll
 for(int d=seven?6:7;d>=0;d--){
  unsigned a0=digit(&sm[row][4*l],d),a1=digit(&sm[row+8][4*l],d);
  unsigned a2=digit(&sm[row+16][4*l],d),a3=digit(&sm[row+24][4*l],d);
  int v[4];
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
   :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  #pragma unroll
  for(int j=0;j<4;j++){
   int col=2*(l%2)+(j&1);
   // 0..15 includes one unmatched (+y,+z) direction.
   int correction=col==0?2048:(seven||col==1)?0:128;
   acc[j]=(acc[j]<<8)+U(I(v[j]+correction));
  }
 }
 __syncwarp();
 #pragma unroll
 for(int j=0;j<4;j++)sm[row+8*(j/2)+16*(l/2)][2*(l%2)+(j&1)]=acc[j];
 __syncwarp();
 #pragma unroll
 for(int j=0;j<4;j++){
  U s=sm[threadIdx.x][j]*(seven?2ull:1ull);
  #pragma unroll
  for(int q=16;q<19;q++){int t=seven&&q==16?0:q;s+=U(coef(j,t))*(fast?bits59(f[t]):fixed64(f[t]));}
  m[j]=rounded(s);
 }
}




