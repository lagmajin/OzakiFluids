foreach($m in 10,9){
 .\duct64.exe 64 1200 $m 1 "tc$m.bin"
 if($LASTEXITCODE){throw "check $m failed"}
}
foreach($r in 0..4){
 $modes=@(0,4,5,6,7,9)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  .\duct64.exe 128 40 $m 1
  if($LASTEXITCODE){throw "test $m failed"}
 }
}
.\duct64.exe 256 100 9 1
