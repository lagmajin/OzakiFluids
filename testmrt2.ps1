foreach($m in 12,11){
 .\mrt2.exe 64 1200 $m 1 "mrt$m.bin"
 if($LASTEXITCODE){throw "validation $m"}
}
foreach($r in 0..4){
 $modes=@(0,1,2,7,8,11)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  .\mrt2.exe 128 30 $m 1
  if($LASTEXITCODE){throw "test $m failed"}
 }
}
