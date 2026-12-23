foreach($r in 0..4){
 $modes=@(1,14,17,20,21,23,24)
 if($r%2){[array]::Reverse($modes)}
 foreach($m in $modes){
  if($m -eq 1){.\mrt2.exe 128 60 1 1}elseif($m -ge 23){.\packed56.exe 128 60 $m 1}else{.\reuse.exe 128 60 $m 1}
  if($LASTEXITCODE){throw "test $m"}
 }
}
