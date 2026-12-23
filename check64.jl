using Printf
function check()
 load(m)=reshape(reinterpret(Float64,read("tc$m.bin")),4,:)
 ref=load(0)
 for m=1:13
  isfile("tc$m.bin")||continue
  v=load(m)
  @assert size(v)==size(ref) && all(isfinite,v)
  @assert (v[1,:].==0)==(ref[1,:].==0)
  a,b=0.,0.
  for i in axes(v,2),j=2:4
   a+=(v[j,i]-ref[j,i])^2
   b+=ref[j,i]^2
  end
  @printf("mode=%d relative_velocity_L2=%.9g max_density_difference=%.8g\n",m,sqrt(a/b),maximum(abs.(v[1,:]-ref[1,:])))
 end
 for (a,b) in [(1,2),(2,3),(5,6),(6,7),(7,8),(6,9),(9,10),(6,11),(11,12),(6,13)]
  if isfile("tc$b.bin")
   @assert read("tc$a.bin")==read("tc$b.bin");println((a,b)," same bits true")
  end
 end
end
check()



