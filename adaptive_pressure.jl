using LinearAlgebra, Random, Printf
include_string(Main,first(split(read("fluidmg.jl",String),"for n in (31,63,127,255)")))
function experiment(n)
 Random.seed!(10); G=gradient(n); A=transpose(G)*G; u=randn(size(G,1)); b=transpose(G)*u
 H=hierarchy(A,n)
 function adaptive()
  x=zeros(length(b)); hist=Float64[]; forced=0
  for k=1:30
   r=b-A*x; t=norm(r)/norm(b);push!(hist,t)
   t<1e-10 && return x,hist,forced
   d=Float64.(cycle(H,1,Float32.(r)))
   # Candidate update is accepted only after a high precision residual check.
   xn=x+d; rn=norm(b-A*xn)
   if !isfinite(rn) || rn>=norm(r)
    forced+=1; d,_=cg(A,r;tol=0.1);xn=x+d
   end
   x=xn
  end
  error("not converged")
 end
 adaptive(); solve_mg(A,b,H)
 times1=[@elapsed adaptive() for _=1:5]
 times2=[@elapsed solve_mg(A,b,H) for _=1:5]
 x,h,f=adaptive()
 @printf("n=%d adaptive_s=%.6f baseline_s=%.6f cycles=%d fallback=%d residual=%.4e\n",n,sort(times1)[3],sort(times2)[3],length(h)-1,f,h[end])
end
for n in (63,127,255)
 experiment(n)
end
