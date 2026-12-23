foreach($r in 0..4){
 $order=@(0,1,2,3,4,6,7,8)
 if($r%2){[array]::Reverse($order)}
 foreach($m in $order){.\duct.exe 224 24 $m 1; if($LASTEXITCODE){throw "mode $m"}}
}
