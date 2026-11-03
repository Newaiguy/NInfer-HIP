@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=%PATH%;C:\Program Files\AMD\ROCm\7.2\bin
cd /d D:\ninfer-hip-migrate\probe_rebuilt
hipcc.exe --offload-arch=gfx1201 -mno-wavefrontsize64 -std=c++20 -O2 bw_probe.cu -o bw_probe.exe
echo BUILD rc=%ERRORLEVEL%
bw_probe.exe
echo RUN rc=%ERRORLEVEL%
