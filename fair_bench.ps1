foreach($r in 0..4){
 $modes=@(1,13,14,15,16,17,18)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  .\precision_fair.exe 128 30 $m 1
  if($LASTEXITCODE){throw "mode $m"}
 }
}
