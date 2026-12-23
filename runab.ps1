$env:Path="$env:CUDA_PATH\bin\x64;$env:Path"
foreach($a in @('128 100 .005 .005 32 5 2','128 100 .005 .005 64 5 2','256 50 .005 .005 64 3 2','256 1200 .005 .005 32 1 2','512 10 .002 .005 32 3 2','128 50 .01 .005 64 1 2','128 200 .0025 .005 64 1 2')){
 $args3=$a.Split(' ')
 .\flowab.exe @args3
 if($LASTEXITCODE -ne 0){Write-Output "failed $a exit $LASTEXITCODE"}
}
