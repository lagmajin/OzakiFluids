foreach($m in 0,1,2,3,4,6,7,8){.\duct.exe 224 30 $m 3}
.\duct.exe 384 200 8 1
if($LASTEXITCODE -ne 0){.\duct.exe 368 200 8 1}
