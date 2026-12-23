using LinearAlgebra
include("adaptive.jl")
# Exact power-of-two equilibration along the contraction dimension.
function balance(A,B)
 D=R[]
 for k in axes(A,2)
  a=maxabs(A[:,k]);b=maxabs(B[k,:])
  d=(a==0 || b==0) ? 0 : round(Int,(log2(Float64(b))-log2(Float64(a)))/2)
  push!(D,big(2)^max(d,0)//big(2)^max(-d,0))
 end
 A*Diagonal(D),Diagonal(inv.(D))*B
end
A=R.(rand(-100:100,8,12))./128
B=R.(rand(-100:100,12,8))./128
for k=1:12
 d=(k%5-2)*5
 A[:,k].*=big(2)^max(d,0)//big(2)^max(-d,0)
 B[k,:].*=big(2)^max(-d,0)//big(2)^max(d,0)
end
X,Y=balance(A,B)
@assert A*B==X*Y
for (label,U,V) in [("before",A,B),("after",X,Y)]
 z=choose(U,V,1//10000;limit=40)
 println(label," ", z===nothing ? "infeasible" : "L=$(z[1]) p=$(z[3]) q=$(z[4]) bound=$(Float64(z[5]))")
 if z!==nothing
  _,_,p,q,e,_,_=z
  Uq,s,_=quant(U,p);Vq,t,_=quant(V,q)
  @assert maxabs(U*V.-s*t.*(Uq*Vq))<=e
 end
end

