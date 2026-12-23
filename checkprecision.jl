using LinearAlgebra
function main()
 a=reshape(reinterpret(Float64,read("precision1.bin")),4,:)
 for m in (13,14,15)
  b=reshape(reinterpret(Float64,read("precision$m.bin")),4,:)
  @assert all(isfinite,b)
  println("mode=",m," relvelocity=",norm(a[2:4,:]-b[2:4,:])/norm(a[2:4,:])," maxdensity=",maximum(abs.(a[1,:]-b[1,:])))
 end
end
main()
