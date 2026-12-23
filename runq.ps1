$env:Path="$env:CUDA_PATH\bin\x64;$env:Path"
foreach($a in @('256 50 .005 .005 32 5 1','256 50 .005 .005 64 3 1','256 1200 .005 .005 32 1 1','512 10 .002 .005 32 3 1','640 10 .001 .005 64 1 3','768 20 .001 .005 32 1 3','864 10 .0008 .005 32 1 3')){
 $args3=$a.Split(' ')
 .\flowab.exe @args3
 if($LASTEXITCODE -ne 0){Write-Output "failed $a exit $LASTEXITCODE"}
}
