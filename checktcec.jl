using LinearAlgebra
a=reshape(reinterpret(Float64,read("hentc1.bin")),4,:)
b=reshape(reinterpret(Float64,read("tcec17.bin")),4,:)
println("relative_velocity=",norm(a[2:4,:]-b[2:4,:])/norm(a[2:4,:])," max_density=",maximum(abs.(a[1,:]-b[1,:])))
