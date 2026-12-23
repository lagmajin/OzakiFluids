using Random, Printf
function test(sparse)
 Random.seed!(123)
 n=16; s=4; b=16
 X=[rand(-15:15,n,n) for _=1:s]
 Y=[rand(-15:15,n,n) for _=1:s]
 if sparse
  X[3].*=0
  Y[2].*=0
 end
 A=sum(b^(i-1).*X[i] for i=1:s)
 B=sum(b^(i-1).*Y[i] for i=1:s)
 pairs=Tuple{Int,Int,Int}[]
 for i=1:s,j=1:s
  h=b^(i+j-2)*maximum(sum(abs.(X[i]),dims=2))*maximum(abs.(Y[j]))
  push!(pairs,(h,i,j))
 end
 sort!(pairs,rev=true)
 tol=1000000
 for method in (:triangular,:bound)
  omitted=Tuple{Int,Int}[]; bound=0
  if method==:bound
   for (h,i,j) in reverse(pairs)
    if bound+h<=tol
     push!(omitted,(i,j));bound+=h
    end
   end
  else
   for d=0:2s-2
    group=[(h,i,j) for (h,i,j) in pairs if i+j-2==d]
    # omit complete lowest significance diagonals first below
   end
   for d=0:2s-2
    group=[(h,i,j) for (h,i,j) in pairs if i+j-2==d]
    hsum=sum(first(x) for x in group)
    if bound+hsum<=tol
     append!(omitted,[(i,j) for (_,i,j) in group]);bound+=hsum
    else
     break
    end
   end
  end
  C=zeros(Int,n,n)
  for i=1:s,j=1:s
   (i,j) in omitted && continue
   C .+= b^(i+j-2).*(X[i]*Y[j])
  end
  err=maximum(abs.(A*B-C))
  @assert err<=bound<=tol
  println("sparse=",sparse," method=",method," products=",s*s-length(omitted),
          " bound=",bound," error=",err)
 end
end
test(false);test(true)
