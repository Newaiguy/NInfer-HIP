@echo off
cd /d D:\ninfer-hip-migrate
set SRC=releases\ninfer-hip-0.1.0-pre-r5
set DST=releases\ninfer-hip-0.1.0-pre-r6
if exist "%DST%" rmdir /s /q "%DST%"
robocopy "%SRC%" "%DST%" /E /NFL /NDL /NJH /NJS /NP >nul
robocopy "infer\src" "%DST%\src\infer\src" /MIR /NFL /NDL /NJH /NJS /NP >nul
robocopy "infer\include" "%DST%\src\infer\include" /MIR /NFL /NDL /NJH /NJS /NP >nul
robocopy "infer\third_party" "%DST%\src\infer\third_party" /MIR /NFL /NDL /NJH /NJS /NP >nul
robocopy "shim" "%DST%\src\shim" /MIR /NFL /NDL /NJH /NJS /NP >nul
robocopy "probe_rebuilt" "%DST%\harness" /MIR /NFL /NDL /NJH /NJS /NP >nul
copy /y "build\infer_mini_nordc.exe" "%DST%\bin\ninfer_mini_nordc.exe" >nul
for %%f in (tasks_cp8km.txt tasks_long.txt tasks_fw64k.txt tasks_fw96k.txt tasks_true128k.txt tasks_t3kL.txt tasks_cp32kL.txt tasks_zh_small.txt tasks_cp64km.txt tasks_t3k.txt tasks_128k.txt) do if exist "%%f" copy /y "%%f" "%DST%\tasks\%%f" >nul
echo SNAP6_OK
dir /b "%DST%"
