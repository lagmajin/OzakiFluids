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
function step(u,v,G,L,dt,nu,mixed,order=1)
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
   if order==3
    xm=x-dt*ux/2;ym=y-dt*vy/2
    ux=interp(u,xm,ym,0.5,0.0);vy=interp(v,xm,ym,0.0,0.5)
    val=cubic(a,x-dt*ux,y-dt*vy,ox,oy)+dt*nu*lap
   elseif order==2
    val=cubic(a,x-dt*ux,y-dt*vy,ox,oy)+dt*nu*lap
   else
    val=interp(a,x-dt*ux,y-dt*vy,ox,oy)+dt*nu*lap
   end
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
weights(z)=(-z*(z-1)*(z-2)/6,(z+1)*(z-1)*(z-2)/2,-(z+1)*z*(z-2)/2,(z+1)*z*(z-1)/6)
function cubic(a,x,y,ox,oy)
 n=size(a,1); x=x*n-ox;y=y*n-oy
 i=floor(Int,x);j=floor(Int,y);w=weights(x-i);q=weights(y-j)
 v=0.0
 for l=1:4,k=1:4
  v+=w[k]*q[l]*a[mod(i+k-2,n)+1,mod(j+l-2,n)+1]
 end
 v
end
function check(n,order,mixed=false,steps=20)
 G=periodic(n);L=G'*G
 u=[sin(2pi*(i-0.5)/n)*cos(2pi*(j-1)/n) for i=1:n,j=1:n]
 v=[-cos(2pi*(i-1)/n)*sin(2pi*(j-0.5)/n) for i=1:n,j=1:n]
 w0=[vec(u);vec(v)]
 exact=exp(-8pi^2*0.01*0.04)*w0
 for _=1:steps
  u,v=step(u,v,G,L,0.04/steps,0.01,mixed,order)
 end
 w=[vec(u);vec(v)]
 @assert norm(G'*w)<1e-7
 err=norm(w-exact)/norm(exact)
 @printf("%d %d %s steps=%d E/E0 %.9f relative_L2 %.6g\n",n,order,mixed,steps,dot(w,w)/dot(w0,w0),err)
 err
end
println("exact E/E0 ",exp(-16pi^2*0.01*0.04))
for n in (32,64)
 e=check(n,1)
 check(n,2)
 @assert check(n,3)<e
 @assert check(n,3,true)<e
end

for steps in (40,80), order in (1,2)
 check(64,order,false,steps)
end
