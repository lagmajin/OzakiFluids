using Random, LinearAlgebra, Printf
Random.seed!(7)
mods=[101,103,107,109,113]
function crtproduct(A,B,ms)
 M=prod(big.(ms))
 C=zeros(BigInt,size(A,1),size(B,2))
 for m in ms
  R=mod.(mod.(A,m)*mod.(B,m),m)
  q=M÷m
  C .+= R .* (q*invmod(q,m))
 end
 mod.(C .+ M÷2,M) .- M÷2
end
A=rand(-100:100,48,48); B=rand(-100:100,48,48)
ref=big.(A)*big.(B)
for l=1:5
 C=crtproduct(A,B,mods[1:l])
 M=prod(big.(mods[1:l]))
 @printf("L=%d M=%s mismatches=%d maxerr=%s\n",l,string(M),count(!iszero,C-ref),string(maximum(abs.(C-ref))))
 if M>2maximum(abs.(ref)); @assert C==ref; end
end
# Minimal sufficient bound via row/column l1/linf
H=maximum(sum(abs.(A),dims=2))*maximum(abs.(B))
println("conservative H=",H," actual=",maximum(abs.(ref)))
for l=1:5
 crtproduct(A,B,mods[1:l])
 t=@elapsed for _=1:10
  crtproduct(A,B,mods[1:l])
 end
 @printf("L=%d mean_ms=%.3f\n",l,100t)
end
