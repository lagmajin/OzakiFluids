include("gpu_fp64.jl")
for label in ("cancellation","tie","subnormal","negative")
 A=zeros(16,16);B=zeros(16,16)
 if label=="cancellation"
  A[1,1:3].=[1.0,2.0^-53,-1.0];B[1:3,1].=1.0
 elseif label=="tie"
  A[1,1:2].=[1.0,2.0^-53];B[1:2,1].=1.0
 elseif label=="subnormal"
  A[1,1]=nextfloat(0.0);B[1,1]=1.0
 else
  A[1,1]=-3.0;B[1,1]=0.25
 end
 C,L=gpu(A,B)
 ref,_,_,_,_=oz2(A,B)
 @assert C==ref
 println(label," result=",C[1,1]," L=",L)
end
