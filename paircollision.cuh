__device__ int red255(int v){
 int b=(v&255)+(v>>8);
 return b-255*(b>127);
}
// Rows 0..15 carry 2 cells each; cols 0..3 and 4..7 read disjoint K halves.
template<bool cached,bool packedBoth=false> __device__ void pairCollision(U*x,U*y,const unsigned*res){
 __shared__ unsigned sm[BS][packedBoth?7:5];
 int id=threadIdx.x,l=id%4,g=id%32/4,row=id/32*32+g;
 #pragma unroll
 for(int p=0;p<3;p++){
  unsigned packed=0,other=0;
  #pragma unroll
  for(int j=0;j<4;j++){
   int q=7+4*p+j;
   int t=int((x[q]+4096)&8191)-4096;
   packed|=(unsigned(t)&255u)<<(8*j);
   if constexpr(packedBoth)other|=((cached?res[q-7]:unsigned(red255(t)))&255u)<<(8*j);
  }
  sm[id][p]=packed;
  if constexpr(packedBoth)sm[id][p+3]=other;
 }
 __syncwarp();
 unsigned w=(g%4==3)?(l==0?0x0000ff01u:0u):(l==g%4?0x01010101u:0u);
 unsigned b0=g<4?w:0,b1=g>=4?w:0;
 int v[2][4];
 #pragma unroll
 for(int d=0;d<2;d++){
  if(!packedBoth&&d){
   __syncwarp();
   #pragma unroll
   for(int p=0;p<3;p++){
    unsigned packed=0;
    #pragma unroll
    for(int j=0;j<4;j++){
     int q=7+4*p+j;
     int t=int((x[q]+4096)&8191)-4096;
     int z=cached?int(res[q-7]):red255(t);
     packed|=(unsigned(z)&255u)<<(8*j);
    }
    sm[id][p]=packed;
  
   }
   __syncwarp();
  }
  int col=l+(packedBoth?d*3:0);
  unsigned a0=l<3?sm[row][col]:0,a1=l<3?sm[row+8][col]:0;
  unsigned a2=l<3?sm[row+16][col]:0,a3=l<3?sm[row+24][col]:0;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
   :"=r"(v[d][0]),"=r"(v[d][1]),"=r"(v[d][2]),"=r"(v[d][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
 }
 __syncwarp();
 #pragma unroll
 for(int j=0;j<4;j++){
  int a=v[0][j];
  sm[row+8*(j/2)+16*(l/2)][2*(l%2)+j%2]=a+256*red255(v[1][j]-a);
 }
 __syncwarp();
 #pragma unroll
 for(int i=0;i<19;i++)y[i]=50*x[i];
 #pragma unroll
 for(int p=0;p<3;p++){
  int q=7+4*p,a=p==2?3:1,b=p==0?3:5;
  U h[4];
  #pragma unroll
  for(int j=0;j<4;j++)h[j]=(x[q+j]+4096)&~8191ull;
  U Q=h[0]+h[1]+h[2]+h[3]+U(I(int(sm[id][p])));
  U r=p==0?h[0]-h[1]+U(I(int(sm[id][3]))):x[q]-x[q+1],s=x[q+2]-x[q+3];
  y[0]-=16*Q;
  y[a]+=8*Q+4*(r+s);y[a+1]+=8*Q-4*(r+s);
  y[b]+=8*Q+4*(r-s);y[b+1]+=8*Q-4*(r-s);
  y[q]-=4*(Q+r);y[q+1]-=4*(Q-r);
  y[q+2]-=4*(Q+s);y[q+3]-=4*(Q-s);
 }
}


