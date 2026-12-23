foreach($m in 0,1,2,3,4,5){
 .\duct.exe 96 1200 $m 1 "field$m.bin"
 if($LASTEXITCODE -ne 0){throw "mode $m failed"}
}
foreach($h in 128,224){
 foreach($m in 0,1,2,3,4){.\duct.exe $h 30 $m 3}
}
.\duct.exe 288 30 2 3
