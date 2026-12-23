using LinearAlgebra
a=reshape(reinterpret(Float64,read("strictfair1.bin")),4,:)
for m in (16,17,18)
 b=reshape(reinterpret(Float64,read("strictfair$m.bin")),4,:)
 println("strict ",m," rel=",norm(a[2:4,:]-b[2:4,:])/norm(a[2:4,:]))
end
