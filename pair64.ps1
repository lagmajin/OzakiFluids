foreach($m in 8,7,6,4){
 .\duct64.exe 64 1200 $m 1 "tc$m.bin"
 if($LASTEXITCODE){throw "check $m failed"}
}
foreach($r in 0..4){
 $modes=@(0,4,5,6,7)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  .\duct64.exe 128 40 $m 1
  if($LASTEXITCODE){throw "test $m failed"}
 }
}
foreach($m in 4,7,6){
 .\duct64.exe 256 30 $m 3
 if($LASTEXITCODE){throw "large $m failed"}
}
