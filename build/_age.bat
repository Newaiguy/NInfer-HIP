@echo off
cd /d D:\ninfer-hip-migrate
if exist build\_gz rmdir /s /q build\_gz
mkdir build\_gz
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" x --output=build\_gz build_nordc\ninfer_hip.lib.goldbak
echo AR_X_DONE
D:\anaconda3\python.exe build\_libage.py
