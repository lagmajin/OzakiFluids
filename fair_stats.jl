using Statistics
for m in (1,13,14,15,16,17,18)
 a=[parse(Float64,split(split(l)[4],"=")[2]) for l in readlines("fair_bench.txt") if occursin(" mode=$m ",l)]
 println(m," ",length(a)," median=",median(a)," range=",extrema(a))
end
