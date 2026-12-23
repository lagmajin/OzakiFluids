using LinearAlgebra, Random, Statistics, Printf
function matrixcheck()
 V=[(0,0,0)]
 for v in [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),(1,0,1),(1,0,-1),(0,1,1),(0,1,-1)]
  push!(V,v,.-v)
 end
 moment(x,y,z)=[1,x,y,z,x*x,y*y,z*z,x*y,x*z,y*z,x*x*y,x*y*y,x*x*z,x*z*z,y*y*z,y*z*z,x*x*y*y,x*x*z*z,y*y*z*z]
 M=hcat([moment(v...) for v in V]...)
 D=Diagonal(vcat(fill(50,10),fill(42,6),fill(34,3)))
 C=Int.(inv(Rational{BigInt}.(M))*D*M)
 function formula(i,q)
  s=i==q ? 50 : 0
  q<7 && return s
  i==0 && return -16
  t=dot(V[i+1],V[q+1])
  i<7 && return t==0 ? 0 : 8+4t
  s+((i-7)÷4==(q-7)÷4 ? -4-2t : 0)
 end
 @assert C==[formula(i,q) for i=0:18,q=0:18]
 @assert M*C==D*M
 mods=[256,255,253,251,247,241,239,233]
 P=prod(Int128.(mods)); H=maximum(sum(abs.(C),dims=2))*Int128(2)^54
 @assert P>2H && H<typemax(Int64)
 println("operator exact; H=",H," M=",P," ratio=",Float64(H/P))
 Random.seed!(2026)
 X=rand(-(1<<54):(1<<54)-1,19,1000)
 for i=1:19
  X[:,i].=-sign.(C[i,:]).*(1<<54)
 end
 Y=Int128.(C)*Int128.(X)
 sumcrt=zeros(Int128,size(Y)); frac=zeros(Float32,size(Y))
 for p in reverse(mods)
  Q=P÷p
  a=mod.(X.+p÷2,p).-p÷2
  t=rem.((C*a).*Int(invmod(Q,p)),p)
  sumcrt.+=Q.*t;frac.+=Float32.(t).*(1f0/p)
 end
 @assert sumcrt.-P.*round.(Int128,frac)==Y
 println("CRT verified including extremal rows")
 for z=-16384:16380
  a=mod(z,256)
  @assert a+256*(mod(z-a+127,255)-127)==z
 end
 @assert mod(32640,65280)==mod(-32640,65280)
 println("two-modulus low part exact; 14 bit counterexample verified")
end
function fields()
 load(m)=reshape(reinterpret(Float64,read("mrt$m.bin")),4,:)
 f=load(0)
 for m=1:12
  @assert isfile("mrt$m.bin")
  b=load(m)
  @assert size(b)==size(f)&&all(isfinite,b)
  e=norm(b[2:4,:]-f[2:4,:])/norm(f[2:4,:])
  if m>=3
   @assert read("mrt$m.bin")==read("mrt2.bin")
  end
  println("mode ",m," velocity relative L2 ",e)
 end
end
matrixcheck()
fields()
for file in ["mrtbase.txt","mrtcompact.txt","mrttwo.txt","mrt192.txt"]
 isfile(file)||continue
 for mode=0:12
  a=[parse(Float64,split(split(l)[4],"=")[2]) for l in readlines(file) if occursin(" mode=$mode ",l)&&!occursin("steps=1200",l)]
  isempty(a)||println(file," mode ",mode," median ",median(a)," range ",extrema(a))
 end
end


