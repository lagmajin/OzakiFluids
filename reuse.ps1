foreach($m in 14,17,19,20,21,22){
 .\reuse.exe 64 1200 $m 1 "reuse$m.bin"
 if($LASTEXITCODE){throw "mode $m failed"}
 if((Get-FileHash "reuse$m.bin").Hash -ne (Get-FileHash "reuse14.bin").Hash){throw "mismatch mode $m"}
}
foreach($r in 0..4){
 $modes=@(1,14,17,19,20,21,22)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  if($m -eq 1){.\mrt2.exe 128 40 1 1}else{.\reuse.exe 128 40 $m 1}
  if($LASTEXITCODE){throw "test $m failed"}
 }
}
