using Random, Printf
const R=Rational{BigInt}
const mods=[101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179]
maxabs(A)=maximum(abs,A)
function quant(A,p)
 s=big(1)//big(2)^p
 X=round.(BigInt,A./s)
 X,s,maxabs(A.-s.*X)
end
function choose(A,B,tol; symmetric=false,limit=30)
 k=size(A,2)
 best=nothing
 for p=0:limit, q=0:limit
  symmetric && p!=q && continue
  X,s,e=quant(A,p); Y,t,f=quant(B,q)
  # A=sX+E, B=tY+F
  err=k*(s*maxabs(X)*f+e*t*maxabs(Y)+e*f)
  err<=tol || continue
  H=maximum(sum(abs.(X),dims=2))*maxabs(Y)
  M=big(1); L=0
  while M<=2H && L<length(mods)
   L+=1; M*=mods[L]
  end
  M>2H || continue
  candidate=(L, p+q, p,q,err,H,M)
  if best===nothing || candidate[1:2]<best[1:2]
   best=candidate
  end
 end
 best
end
function run(A,B,tol,label)
 for sym in (true,false)
  z=choose(A,B,tol;symmetric=sym)
  if z===nothing
   println(label," symmetric=",sym," no feasible choice");continue
  end
  L,_,p,q,bound,H,M=z
  X,s,_=quant(A,p);Y,t,_=quant(B,q)
  actual=maxabs(A*B.-(s*t).*(X*Y))
  @assert actual<=bound && M>2H
  println(label," symmetric=",sym," p=",p," q=",q," L=",L,
          " bound=",Float64(bound)," actual=",Float64(actual))
 end
end
Random.seed!(19)
A=R.(rand(-100:100,8,12))./128
B=R.(rand(-100:100,12,8))./128
run(A,B,1//10000,"balanced")
run(A./256,B.*256,1//10000,"unbalanced")
run(A.*(big(1)//2^16),B.*2^16,1//10000,"wide")
