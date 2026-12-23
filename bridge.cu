#define main integer_demo_main
#include "ozaki.cu"
#undef main
#include <fstream>
int main(int argc,char**argv){
 if(argc!=3)return 2;
 std::ifstream in(argv[1],std::ios::binary);
 std::ofstream out(argv[2],std::ios::binary);
 int n=0,L=0;in.read((char*)&n,4);in.read((char*)&L,4);
 if(!in||n<1||n>2048||L<1||L>30)return 3;
 size_t N=size_t(n)*n;
 std::vector<int8_t> a(N),b(N);std::vector<int> c(N);
 int8_t *da,*db;int*dc;
 CK(cudaMalloc(&da,N));CK(cudaMalloc(&db,N));CK(cudaMalloc(&dc,N*4));
 for(int h=0;h<L;h++){
  in.read((char*)a.data(),N);in.read((char*)b.data(),N);if(!in)return 4;
  CK(cudaMemcpy(da,a.data(),N,cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db,b.data(),N,cudaMemcpyHostToDevice));
  if(n%64==0)tiled<<<dim3(n/64,n/64),512>>>(da,db,dc,n);
  else if(n%16==0)tensor<<<dim3(n/16,n/16),32>>>(da,db,dc,n);
  else multiply<<<dim3((n+15)/16,(n+15)/16),dim3(16,16)>>>(da,db,dc,n,2147483647);
  CK(cudaGetLastError());
  CK(cudaMemcpy(c.data(),dc,N*4,cudaMemcpyDeviceToHost));
  out.write((char*)c.data(),N*4);
 }
 CK(cudaFree(da));CK(cudaFree(db));CK(cudaFree(dc));
 return out?0:5;
}
