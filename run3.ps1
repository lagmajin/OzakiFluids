$env:Path="$env:CUDA_PATH\bin\x64;$env:Path"
function Invoke-FlowTest($params3){
  & .\flow3.exe @params3
  if($LASTEXITCODE -ne 0){throw "flow solver exit $LASTEXITCODE"}
}
Invoke-FlowTest @(64,50,.01,.01,64,2,0)
Invoke-FlowTest @(128,50,.01,.01,64,2,0)
foreach($n in 128,256){
 foreach($bits in 32,64){Invoke-FlowTest @($n,100,.005,.005,$bits,3,0)}
}
Invoke-FlowTest @(384,30,.003,.005,64,3,0)
Invoke-FlowTest @(512,20,.002,.005,32,3,0)
Invoke-FlowTest @(256,1200,.005,.005,32,3,8)
ffmpeg -loglevel error -y -f rawvideo -pixel_format rgb24 -video_size 640x640 -framerate 24 -i curl.rgb -pix_fmt yuv420p -crf 17 -movflags +faststart vortex3.mp4
