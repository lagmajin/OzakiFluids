foreach($m in 0..6){
 .\mrt.exe 64 1200 $m 1 "mrt$m.bin"
 if($LASTEXITCODE){throw "validation $m"}
}
foreach($r in 0..4){
 $modes=@(0,1,2,3,4)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  .\mrt.exe 128 24 $m 1
  if($LASTEXITCODE){throw "test $m"}
 }
}
