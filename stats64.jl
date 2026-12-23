using Statistics,Printf
for name in ["seven64","fast64","final64"]
 rows=readlines(name*".txt")
 for h in (128,256), m=0:13
  ms=[parse(Float64,split(split(row)[4],"=")[2]) for row in rows if startswith(row,"h=$h ") && occursin(" mode=$m ",row) && !occursin(" steps=100 ",row)]
  isempty(ms) && continue
  @printf("%s H=%d mode=%d n=%d median=%.6f range=[%.6f,%.6f]\n",name,h,m,length(ms),median(ms),extrema(ms)...)
 end
end
