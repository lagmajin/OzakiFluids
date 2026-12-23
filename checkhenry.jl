using LinearAlgebra
function main()
 load(m)=reshape(reinterpret(Float64,read("henry$m.bin")),4,:)
 a=load(1)
 for m in (13,14)
  b=load(m)
  @assert all(isfinite,b)
  println(m," velocity_rel=",norm(a[2:4,:]-b[2:4,:])/norm(a[2:4,:])," rho_max=",maximum(abs.(a[1,:]-b[1,:])))
 end
end
main()
