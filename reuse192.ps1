foreach($m in 14,20,21){
 .\reuse.exe 64 6000 $m 1 "carry$m.bin"
 if($LASTEXITCODE){throw "long $m"}
}
foreach($r in 0..4){
 $modes=@(1,14,17,19,20,21,22)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  if($m -eq 1){.\mrt2.exe 192 24 1 1}else{.\reuse.exe 192 24 $m 1}
  if($LASTEXITCODE){throw "test $m failed"}
 }
}
