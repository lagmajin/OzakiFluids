foreach($r in 0..4){
 $modes=@(0,1,2,7,8,11)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  .\mrt2.exe 192 24 $m 1
  if($LASTEXITCODE){throw "test $m failed"}
 }
}
