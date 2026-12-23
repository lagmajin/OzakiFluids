.\mrt2.exe 64 6000 0 1 ref6000.bin
if($LASTEXITCODE){throw 'reference'}
foreach($m in 14,16){
 .\stages.exe 64 6000 $m 1 "longstage$m.bin"
 if($LASTEXITCODE){throw "long $m"}
}
