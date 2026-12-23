foreach($r in 0..4){
 $modes=@(0,1,2,7,8)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  .\mrt.exe 256 16 $m 1
  if($LASTEXITCODE){throw "test $m failed"}
 }
}
