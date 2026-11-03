@echo off
cd /d D:\ninfer-hip-migrate
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
call "C:\Program Files\AMD\ROCm\7.2\bin\hipvars.bat" >nul 2>&1
"C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe" -O3 --offload-arch=gfx1201 -mno-wavefrontsize64 -std=c++17 probe_rebuilt\gpustate.cpp -o build\gpustate.exe
echo RC=%ERRORLEVEL%
if exist build\gpustate.exe (echo BUILT) else (echo NOEXE)
echo ALLDONE_GS