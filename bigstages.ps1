foreach($m in 1,14,16,17){
 if($m -eq 1){.\mrt2.exe 256 60 1 1}else{.\stages.exe 256 60 $m 1}
 if($LASTEXITCODE){throw "large mode $m"}
}
