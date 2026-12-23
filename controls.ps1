foreach($m in 17,18){
 .\stages.exe 64 1200 $m 1 "stage$m.bin"
 if($LASTEXITCODE){throw "mode $m"}
}
foreach($r in 0..4){
 $modes=@(1,14,17,16,18)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  if($m -eq 1){.\mrt2.exe 192 24 1 1}else{.\stages.exe 192 24 $m 1}
  if($LASTEXITCODE){throw "test $m"}
 }
}
