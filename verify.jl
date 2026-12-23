using LinearAlgebra, Random, Printf
Random.seed!(42)
# Exact integer digit products, radix 16, signed digits
function experiment(n,s,t)
 A=rand(-255:255,n,n); B=rand(-255:255,n,n)
 X=[sign.(A).*(abs.(A).÷16^i .%16) for i=0:s-1]
 Y=[sign.(B).*(abs.(B).÷16^i .%16) for i=0:s-1]
 C=zeros(Int,n,n); bound=zeros(Int,n,n); count=0
 for i=0:s-1,j=0:s-1
  if i+j<=t
   C .+= (X[i+1]*Y[j+1]).*16^(i+j); count+=1
  else
   bound .+= (abs.(X[i+1])*abs.(Y[j+1])).*16^(i+j)
  end
 end
 err=abs.(A*B-C)
 @assert all(err .<= bound)
 @printf("n=%d s=%d t=%d products=%d/%d maxerr=%d maxbound=%d\n",n,s,t,count,s*s,maximum(err),maximum(bound))
end
for t=0:2
 experiment(32,2,t)
end
# Low rank update exact integer identity
n=64; r=2
A=rand(-4:4,n,n); B=rand(-4:4,n,n)
U=rand(-4:4,n,r); V=rand(-4:4,n,r)
D=(A*B)+(U*(V'*B))
@assert D==(A+U*V')*B
println("update scalar multiplies ",2n*n*r," vs recompute ",n^3)
# Cancellation invalidates relative bound from unsigned terms
x=[1,1]; y=[100,-99]
println("cancellation exact=",dot(x,y)," absolute sum=",dot(abs.(x),abs.(y)))
