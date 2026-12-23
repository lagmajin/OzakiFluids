using Random, LinearAlgebra, Printf
function main()
Random.seed!(22)
n=128; t=16
A=rand(-7:7,n,n); B=rand(-7:7,n,n)
for i=1:n
 A[i,:] .*= 2^(div(i-1,t)%4*3)
 B[:,i] .*= 2^(div(i-1,t)%4*3)
end
mods=[101,103,107,109,113,127,131,137]
function needed(h)
 m=big(1); l=0
 while m<=2big(h)
  l+=1; m*=mods[l]
 end
 l
end
globalH=maximum(sum(abs.(A),dims=2))*maximum(abs.(B))
globalL=needed(globalH)
total=0; maxerr=0
for i=1:t:n,j=1:t:n
 X=A[i:i+t-1,:]; Y=B[:,j:j+t-1]
 H=maximum(sum(abs.(X),dims=2))*maximum(abs.(Y))
 L=needed(H); total+=L
 M=prod(big.(mods[1:L]))
 Z=big.(X)*big.(Y)
 @assert maximum(abs.(Z))*2<M
end
println("global H=",globalH," L=",globalL," global tile-passes=",globalL*(n÷t)^2," adaptive tile-passes=",total)

end
main()

