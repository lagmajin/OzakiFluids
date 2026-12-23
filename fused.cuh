// Exact high part on integer ALUs, low signed 13 bits via CRT(256,255).
template<bool halfRate> __device__ void fused(U*x,U*y){
 __shared__ int sm[BS][13];
 int id=threadIdx.x,l=id%4,g=id%32/4;
 #pragma unroll
 for(int q=0;q<12;q++)sm[id][q]=int((x[7+q]+4096)&8191)-4096;
 __syncwarp();
 unsigned b=l!=g/3?0:g%3==0?0x01010101:g%3==1?0x0000ff01:0xff010000;
 #pragma unroll
 for(int h=0;h<32;h+=16){
  int row=id/32*32+h+g;
  int v[2][4];
  #pragma unroll
  for(int d=0;d<2;d++){
   unsigned z[2]={};
   #pragma unroll
   for(int r=0;r<2;r++){
    #pragma unroll
    for(int k=0;k<4;k++){
     int t=l==3?0:sm[row+8*r][4*l+k];
     if(d){ t=(t&255)+(t>>8); t-=255*(t>127); }
     z[r]|=(unsigned(t)&255u)<<(8*k);
    }
   }
   asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
    :"=r"(v[d][0]),"=r"(v[d][1]),"=r"(v[d][2]),"=r"(v[d][3]):"r"(z[0]),"r"(z[1]),"r"(b));
  }
  __syncwarp();
  #pragma unroll
  for(int j=0;j<4;j++){
   int a=v[0][j];
   int t=v[1][j]-a; t=(t&255)+(t>>8); t-=255*(t>127);
   sm[row+8*(j/2)][2*l+j%2]=a+256*t;
  }
  __syncwarp();
 }
 #pragma unroll
 for(int i=0;i<19;i++)y[i]=(halfRate?25:50)*x[i];
 #pragma unroll
 for(int p=0;p<3;p++){
  int q=7+4*p,a=p==2?3:1,b=p==0?3:5;
  U h[4];
  #pragma unroll
  for(int j=0;j<4;j++)h[j]=(x[q+j]+4096)&~8191ull;
  U Q=h[0]+h[1]+h[2]+h[3]+sm[id][3*p];
  U r=h[0]-h[1]+sm[id][3*p+1];
  U s=p==2?x[17]-x[18]:h[2]-h[3]+sm[id][3*p+2];
  constexpr U k=halfRate?2:4;
  y[0]-=4*k*Q;
  y[a]+=2*k*Q+k*(r+s);y[a+1]+=2*k*Q-k*(r+s);
  y[b]+=2*k*Q+k*(r-s);y[b+1]+=2*k*Q-k*(r-s);
  y[q]-=k*(Q+r);y[q+1]-=k*(Q-r);
  y[q+2]-=k*(Q+s);y[q+3]-=k*(Q-s);
 }
}

