foreach($m in 11,13,14,15,16){
 .\stages.exe 64 1200 $m 1 "stage$m.bin"
 if($LASTEXITCODE){throw "validation $m"}
}
foreach($r in 0..4){
 $modes=@(1,11,13,14,15,16)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  if($m -eq 1){.\mrt2.exe 128 30 1 1}else{.\stages.exe 128 30 $m 1}
  if($LASTEXITCODE){throw "test $m failed"}
 }
}
