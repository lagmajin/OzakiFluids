using SparseArrays, LinearAlgebra, Random, Printf
function gradient(n)
 h=1/(n+1)
 D=spzeros(Float64,n+1,n)
 for i=1:n
  D[i,i]=1/h
  D[i+1,i]=-1/h
 end
 Iden=spdiagm(0=>ones(n))
 vcat(kron(Iden,D),kron(D,Iden))
end
function cg(A,b;tol=1e-10,maxiter=5000)
 x=zeros(eltype(b),length(b));r=copy(b);p=copy(r);rr=dot(r,r)
 target=tol*norm(b)
 rr==0 && return x,0
 for it=1:maxiter
  Ap=A*p
  alpha=rr/dot(p,Ap)
  x .+= alpha.*p
  r .-= alpha.*Ap
  rrnew=dot(r,r)
  sqrt(rrnew)<=target && return x,it
  p .= r .+ (rrnew/rr).*p
  rr=rrnew
 end
 error("CG did not converge")
end
function refine(A,b;tol=1e-10)
 A32=Float32.(A)
 x=zeros(Float64,length(b));ninner=0
 for outer=0:12
  r=b-A*x
  norm(r)<=tol*norm(b) && return x,ninner,outer
  d,it=cg(A32,Float32.(r);tol=1e-3)
  x .+= Float64.(d);ninner+=it
 end
 error("refinement failed")
end
function main(n)
 Random.seed!(13)
 G=gradient(n); L=transpose(G)*G
 h=1/(n+1)
 # Manufactured potential plus perturbation on faces.
 phi=[sin(pi*i*h)*sin(2pi*j*h) for i=1:n,j=1:n][:]
 u=G*phi .+ 0.1.*randn(size(G,1))
 b=transpose(G)*u
 cg(L,b);refine(L,b)
 t1=@elapsed p,it=cg(L,b)
 t2=@elapsed q,ii,oo=refine(L,b)
 for (name,x,its,outs,t) in [("FP64 CG",p,it,0,t1),("mixed",q,ii,oo,t2)]
  rel=norm(b-L*x)/norm(b)
  div=norm(transpose(G)*(u-G*x))
  @printf("n=%d %s iterations=%d outer=%d seconds=%.6f true_relres=%.3e divergence=%.3e initial=%.3e\n",n,name,its,outs,t,rel,div,norm(b))
  @assert rel<2e-10
  @assert abs(div-norm(b-L*x))<1e-9*norm(b)
 end
end
for n in (32,64,128)
 main(n)
end
