@echo off
set NINFER_ARGV=1
set "EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe"
set "MODEL=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
for %%F in ("%EXE%") do @echo SZ=%%~zF
set "PATH=%PATH%;C:\Program Files\AMD\ROCm\7.2\bin"
echo GO
"%EXE%" "%MODEL%" --chat --ctx 512 --kv rk4v4-e8
echo RC=%ERRORLEVEL%
