include("fp64.jl")
function gpu(A::Matrix{Float64},B::Matrix{Float64})
 n=size(A,1)
 @assert size(A)==size(B)==(n,n)
 X,dx=integerize(A);Y,dy=integerize(B)
 H=maximum(sum(abs.(X),dims=2))*maximum(abs.(Y))
 M=big(1);L=0
 while M<=2H && L<length(primes8)
  L+=1;M*=primes8[L]
 end
 M>2H || error("insufficient moduli")
 L==0 && return zeros(n,n),0
 open("gpu-input.bin","w") do io
  write(io,Int32(n),Int32(L))
  for m in primes8[1:L], V in (X,Y)
   W=mod.(V,m)
   W=Int8.(map(x->x>m÷2 ? x-m : x,W))
   write(io,vec(permutedims(W)))
  end
 end
 exe=joinpath(@__DIR__,"bridge.exe")
  run(Cmd([exe,"gpu-input.bin","gpu-output.bin"]))
 Z=zeros(BigInt,n,n)
 open("gpu-output.bin","r") do io
  for m in primes8[1:L]
   raw=Matrix(transpose(reshape(read!(io,Vector{Int32}(undef,n*n)),n,n)))
   q=M÷m
   Z .+= mod.(raw,m).*(q*invmod(q,m))
  end
 end
 Z=mod.(Z .+ M÷2,M).-M÷2
 @assert Z==X*Y
 Float64.(Z .// (dx*dy)),L
end
Random.seed!(42)
for n in (16,64,128)
 A=randn(n,n);B=randn(n,n)
 t=@elapsed C,L=gpu(A,B)
 Cref,Lref=oz2(A,B)
 @assert C==Cref
 println("GPU FP64 n=",n," L=",L," end_to_end_s=",t,
         " max_difference_native=",maximum(abs.(C-A*B)))
end



