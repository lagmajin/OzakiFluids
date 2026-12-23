foreach($m in 12,11,13){.\duct64.exe 64 1200 $m 1 tc$m.bin;if($LASTEXITCODE){throw "validation $m"}}
foreach($r in 0..4){
 $modes=@(4,11)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  .\duct64.exe 256 50 $m 1
  if($LASTEXITCODE){throw "large $m failed"}
 }
}
