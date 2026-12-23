using SparseArrays, LinearAlgebra, Random, Printf
include_string(Main,first(split(read("fluid.jl",String),"for n in (32,64,128)")))
function prolong(n)
 m=(n-1)÷2
 P=spzeros(Float32,n,m)
 for j=1:m
  P[2j,j]=1
  P[2j-1,j]=0.5
  P[2j+1,j]=0.5
 end
 kron(P,P)
end
function hierarchy(A,n)
 mats=SparseMatrixCSC{Float32,Int}[]
 ps=SparseMatrixCSC{Float32,Int}[]
 invdiag=Vector{Float32}[]
 a=Float32.(A)
 while true
  push!(mats,a);push!(invdiag,1f0./diag(a))
  n<=3 && break
  p=prolong(n);push!(ps,p)
  a=sparse(transpose(p)*a*p);n=(n-1)÷2
 end
 coarse=inv(Matrix(last(mats)))
 mats,ps,invdiag,coarse
end
function cycle(H,level,b)
 mats,ps,di,coarse=H
 level==length(mats) && return coarse*b
 A=mats[level];P=ps[level]
 x=zeros(Float32,length(b))
 for _=1:3
  x .+= (2f0/3f0).*di[level].*(b-A*x)
 end
 r=transpose(P)*(b-A*x)
 x .+= P*cycle(H,level+1,r)
 for _=1:3
  x .+= (2f0/3f0).*di[level].*(b-A*x)
 end
 x
end
function solve_mg(A,b,H;tol=1e-10)
 x=zeros(Float64,length(b))
 for it=0:30
  r=b-A*x
  norm(r)<=tol*norm(b) && return x,it
  x .+= Float64.(cycle(H,1,Float32.(r)))
 end
 error("MG failed")
end
for n in (31,63,127,255)
 Random.seed!(10)
 G=gradient(n);A=transpose(G)*G
 u=randn(size(G,1));b=transpose(G)*u
 ts=@elapsed H=hierarchy(A,n)
 solve_mg(A,b,H);cg(A,b)
 t=@elapsed x,it=solve_mg(A,b,H)
 tc=@elapsed y,ic=cg(A,b)
 r=norm(b-A*x)/norm(b)
 @printf("n=%d setup=%.4f mg=%.4f cycles=%d cg=%.4f cg_iters=%d relres=%.3e divergence=%.3e\n",n,ts,t,it,tc,ic,r,norm(transpose(G)*(u-G*x)))
 @assert r<=1e-10
end
