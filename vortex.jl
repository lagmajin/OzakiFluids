using SparseArrays, LinearAlgebra, Printf
include_string(Main,first(split(read("fluid.jl",String),"for n in (32,64,128)")))
function periodic(n)
 h=1/n
 D=spzeros(Float64,n,n)
 for i=1:n
  D[i,i]=-1/h;D[i,mod1(i+1,n)]=1/h
 end
 E=spdiagm(0=>ones(n))
 vcat(kron(E,D),kron(D,E))
end
function interp(a,x,y,ox,oy)
 n=size(a,1);xx=x*n-ox;yy=y*n-oy
 i=floor(Int,xx);j=floor(Int,yy);s=xx-i;t=yy-j
 (1-s)*(1-t)*a[mod(i,n)+1,mod(j,n)+1]+s*(1-t)*a[mod(i+1,n)+1,mod(j,n)+1]+
 (1-s)*t*a[mod(i,n)+1,mod(j+1,n)+1]+s*t*a[mod(i+1,n)+1,mod(j+1,n)+1]
end
function step(u,v,G,L,dt,nu,mixed)
 n=size(u,1);h=1/n
 un=similar(u);vn=similar(v)
 for j=1:n,i=1:n
  for component=1:2
   ox=component==1 ? 0.5 : 0.0
   oy=component==2 ? 0.5 : 0.0
   x=(i-1+ox)*h;y=(j-1+oy)*h
   ux=interp(u,x,y,0.5,0.0);vy=interp(v,x,y,0.0,0.5)
   a=component==1 ? u : v
   lap=(a[mod1(i+1,n),j]+a[mod1(i-1,n),j]+a[i,mod1(j+1,n)]+a[i,mod1(j-1,n)]-4a[i,j])/h^2
   val=interp(a,x-dt*ux,y-dt*vy,ox,oy)+dt*nu*lap
   if component==1;un[i,j]=val;else;vn[i,j]=val;end
  end
 end
 w=vcat(vec(un),vec(vn));b=transpose(G)*w
 b .-= sum(b)/length(b)
 if mixed
  p,_,_=refine(L,b)
 else
  p,_=cg(L,b)
 end
 p .-= sum(p)/length(p)
 w .-= G*p
 reshape(w[1:n*n],n,n),reshape(w[n*n+1:end],n,n)
end
function simulate(n,mixed)
 G=periodic(n);L=transpose(G)*G
 u=[sin(2pi*(i-0.5)/n)*cos(2pi*(j-1)/n) for i=1:n,j=1:n]
 v=[-cos(2pi*(i-1)/n)*sin(2pi*(j-0.5)/n) for i=1:n,j=1:n]
 energy(u,v)=sum(abs2,u)+sum(abs2,v)
 e0=energy(u,v)
 for _=1:20
  u,v=step(u,v,G,L,0.002,0.01,mixed)
 end
 div=norm(transpose(G)*vcat(vec(u),vec(v)))
 println("n=",n," mixed=",mixed," energy_ratio=",energy(u,v)/e0," divergence=",div)
 @assert div<1e-7
 u,v
end
for n in (32,64)
 u,v=simulate(n,false);a,b=simulate(n,true)
 println("velocity RMS difference=",sqrt((sum(abs2,a-u)+sum(abs2,b-v))/(2n*n)))
end
