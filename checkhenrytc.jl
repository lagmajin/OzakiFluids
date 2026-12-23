using LinearAlgebra
function main()
 a=reshape(reinterpret(Float64,read("hentc1.bin")),4,:)
 for m in (15,16)
  b=reshape(reinterpret(Float64,read("hentc$m.bin")),4,:)
  @assert all(isfinite,b)
  println(m," relative_velocity=",norm(a[2:4,:]-b[2:4,:])/norm(a[2:4,:])," max_density=",maximum(abs.(a[1,:]-b[1,:])))
 end
end
main()
