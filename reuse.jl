using Statistics,LinearAlgebra
red(v)=begin
 b=(v&255)+(v>>8)
 b-255*(b>127)
end
function verify()
 for e in 0:8191, f in 0:8191
  c=(e-f+4096)>>13
  l=e-f-8192c
  @assert red(red(e)-red(f)-32c)==mod(l+127,255)-127
 end
 println("67108864 low-bit pairs verified")
 load(path)=reshape(reinterpret(Float64,read(path)),4,:)
 for (ref,stem,modes) in [("mrt0.bin","reuse",[14,17,19,20,21,22]),("ref6000.bin","carry",[14,20,21])]
  a=load(ref)
  for m in modes
   path=stem*string(m)*".bin"; isfile(path)||continue
   b=load(path)
   @assert read(path)==read(stem*"14.bin")
   @assert all(isfinite,b)
   println(stem,m," relativeL2=",norm(a[2:4,:]-b[2:4,:])/norm(a[2:4,:])," maxDensityError=",maximum(abs.(a[1,:]-b[1,:])))
  end
 end
 for file in ["reuse.txt","reuse192.txt","reuse256.txt"]
  isfile(file)||continue
  for m in (1,14,17,19,20,21,22)
   t=[parse(Float64,split(split(s)[4],"=")[2]) for s in readlines(file) if occursin(" mode=$m ",s)&&!startswith(s,"h=64 ")]
   isempty(t)||println(file," mode=",m," n=",length(t)," median=",median(t)," minmax=",extrema(t))
  end
 end
end
verify()
