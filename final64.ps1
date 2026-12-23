.\duct64.exe 64 1200 13 1 tc13.bin
foreach($h in 128,256){
 foreach($r in 0..4){
  $modes=@(0,4,11,13)
  if($r%2){[array]::Reverse($modes)}
  foreach($m in $modes){
   $steps=if($h -eq 128){60}else{12}
   .\duct64.exe $h $steps $m 1
   if($LASTEXITCODE){throw "test $m failed"}
  }
 }
}
.\duct64.exe 256 100 11 1
