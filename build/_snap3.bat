@echo off
set "SRC=D:\ninfer-hip-migrate\publish\ninfer-hip"
set "DST=D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r3"
if exist "%DST%" rmdir /s /q "%DST%"
robocopy "%SRC%" "%DST%" /E /NFL /NDL /NJH /NJS /NP >nul
if not exist "%DST%\bin" mkdir "%DST%\bin"
copy /y "D:\ninfer-hip-migrate\build\infer_mini_nordc.exe" "%DST%\bin\ninfer_mini_nordc.exe" >nul
echo SNAP_R3_OK
