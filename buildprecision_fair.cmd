@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -std=c++17 -O3 -arch=sm_89 precision_fair.cu  -o precision_fair.exe






