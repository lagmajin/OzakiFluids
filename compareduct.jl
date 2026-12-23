using LinearAlgebra, Printf
function report()
h=96
readfield(path)=reshape(reinterpret(Float32,read(path)),4,:)
A=readfield("field1.bin")
for m in 0:8
 path="field$m.bin"
 isfile(path)||continue
 B=readfield(path)
 e=0.;s=0.;peak=0.
 for i in 1:3h^3
  @assert (A[1,i]==0)==(B[1,i]==0)
  for j=2:4
   d=Float64(A[j,i])-B[j,i]
   e+=d^2;s+=Float64(A[j,i])^2;peak=max(peak,abs(d))
  end
 end
 @printf("mode=%d L2rel=%.9g max_abs=%.9g\n",m,sqrt(e/s),peak)
 m==0 && @assert A==B
end
@assert readfield("field3.bin")==readfield("field5.bin")
@assert readfield("field7.bin")==readfield("field2.bin")
@assert readfield("field8.bin")==readfield("field6.bin")
if isfile("strict4.bin")
 println("fmad=false exact equality ",readfield("strict3.bin")==readfield("strict4.bin"))
end
palette=[(242,68,78),(14,26,52),(21,104,144),(56,201,183),(253,231,124)]
open("duct.rgb","w") do f
 for y in h:-1:1,x=1:3h
  r,u,v,w=reshape(A,4,3h,h,h)[:,x,y,55]
  t=clamp(u/.018+1,0,4); k=min(4,floor(Int,t)+1);a=t-k+1
  for c=1:3
   write(f,r==0 ? UInt8(225) : round(UInt8,(1-a)*palette[k][c]+a*palette[k+1][c]))
  end
 end
end


end
report()
