using Random, LinearAlgebra
const primes8=[127,113,109,107,103,101,97,89,83,79,73,71,67,61,59,53,47,43,41,37,31,29,23,19,17,13,11,7,5,3,2]
function integerize(A::Matrix{Float64})
 all(isfinite,A) || error("finite inputs required")
 Q=Rational{BigInt}.(A)
 d=maximum(denominator,Q)
 X=map(q->numerator(q)*(d÷denominator(q)),Q)
 X,d
end
function oz2(A::Matrix{Float64},B::Matrix{Float64})
 X,dx=integerize(A);Y,dy=integerize(B)
 H=maximum(sum(abs.(X),dims=2))*maximum(abs.(Y))
 M=big(1); L=0
 while M<=2H && L<length(primes8)
  L+=1; M*=primes8[L]
 end
 M>2H || error("insufficient pairwise coprime INT8 moduli")
 Z=zeros(BigInt,size(A,1),size(B,2))
 for m in primes8[1:L]
  # k*(m-1)^2 < 2^63 for these small test matrices.
  size(X,2)*(m-1)^2 < typemax(Int64) || error("accumulator overflow")
  R=mod.(Int64.(mod.(X,m))*Int64.(mod.(Y,m)),m)
  q=M÷m
  Z .+= R .* (q*invmod(q,m))
 end
 Z=mod.(Z .+ M÷2,M) .- M÷2
 # M may be even if the final prime 2 was needed; strict M>2H excludes ties.
 Q=Z .// (dx*dy)
 Float64.(Q),L,Z,X*Y,Q
end
function test(A,B,label)
 try
  C,L,Z,ref,Q=oz2(A,B)
  @assert Z==ref
  setprecision(BigFloat,8192) do
   rounded=Float64.(BigFloat.(Q))
   @assert C==rounded
  end
  println(label," L=",L," exact integer reconstruction and FP64 rounding verified")
 catch e
  println(label," failed: ",sprint(showerror,e))
  rethrow()
 end
end
Random.seed!(71)
test(randn(12,16),randn(16,12),"normal")
test([1.0 1.0 1.0],[1.0,2.0^-53,-1.0][:,:],"cancellation")
test([1.0 2.0^-52],[1.0,0.5][:,:],"tie")
test([nextfloat(0.0) 0.0],[1.0,1.0][:,:],"subnormal")
try
 oz2([2.0^500 2.0^-500],[1.0,1.0][:,:])
 error("expected range rejection")
catch e
 println("wide exponent: ",sprint(showerror,e))
end
