@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PATH=%PATH%;C:\Program Files\AMD\ROCm\7.2\bin
"C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe" --offload-arch=gfx1201 -mno-wavefrontsize64 -I"D:\ninfer-hip-migrate\shim" -I"C:\Program Files\AMD\ROCm\7.2\include" "D:\ninfer-hip-migrate\probe_rebuilt\_q8val.cpp" -o "D:\ninfer-hip-migrate\probe_rebuilt\_q8val.exe"
