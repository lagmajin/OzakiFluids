using Statistics, LinearAlgebra
function check()
 for t=-4096:4095
  a=(t&255)+(t>>8)
  @assert a-255*(a>127)==mod(t+127,255)-127
 end
 for a=-512:508,b=-508:508
  t=b-a; z=(t&255)+(t>>8)
  @assert z-255*(z>127)==mod(t+127,255)-127
 end
 readf(p)=reshape(reinterpret(Float64,read(p)),4,:)
 ref=readf("mrt0.bin")
 for m in (11,13,14,15,16,17,18)
  file="stage$m.bin";isfile(file)||continue
  x=readf(file)
  @assert all(isfinite,x)&&size(x)==size(ref)&&(x[1,:].==0)==(ref[1,:].==0)
  println("mode ",m," relL2=",norm(x[2:4,:]-ref[2:4,:])/norm(ref[2:4,:])," max_drho=",maximum(abs.(x[1,:]-ref[1,:])))
 end
 for (a,b) in [(11,13),(14,15),(14,17),(16,18)]
  if isfile("stage$b.bin")
   @assert read("stage$a.bin")==read("stage$b.bin")
   println("equal ",a," ",b)
  end
 end
 for file in ["stages.txt","controls.txt","bigstages.txt"]
  isfile(file)||continue
  for m in (1,11,13,14,15,16,17,18)
   t=[parse(Float64,split(split(s)[4],"=")[2]) for s in readlines(file) if occursin(" mode=$m ",s)&&!startswith(s,"h=64 ")]
   isempty(t)||println(file," mode=",m," n=",length(t)," median=",median(t)," minmax=",extrema(t))
  end
 end
end
check()
if isfile("ref6000.bin")
 for m in (14,16)
  f="longstage$m.bin"
  isfile(f)||continue
  a=reshape(reinterpret(Float64,read("ref6000.bin")),4,:)
  b=reshape(reinterpret(Float64,read(f)),4,:)
  @assert size(a)==size(b)&&all(isfinite,b)
  println("6000 steps ",m," velocity relL2 ",norm(b[2:4,:]-a[2:4,:])/norm(a[2:4,:])," density max ",maximum(abs.(a[1,:]-b[1,:])))
 end
end
