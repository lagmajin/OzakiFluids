$ErrorActionPreference="Stop"
foreach($m in 0..6){
 .\duct64.exe 64 1200 $m 1 "tc$m.bin"
 if($LASTEXITCODE){throw "validation $m"}
}
foreach($h in 96,192){
 foreach($m in 0,2,4,5,6,1){
  .\duct64.exe $h 24 $m 3
  if($LASTEXITCODE){throw "bench $h $m"}
 }
}
foreach($m in 4,5){.\duct64.exe 256 24 $m 1}
