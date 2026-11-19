@echo off
setlocal
set R1=D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r1
set R2=D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r2
if exist "%R2%" rmdir /s /q "%R2%"
robocopy "%R1%" "%R2%" /E /NFL /NDL /NJH /NJS /NP > nul
echo BASE_DONE
robocopy D:\ninfer-hip-migrate\ninfer\src "%R2%\src\infer\src" /MIR /NFL /NDL /NJH /NJS /NP > nul
robocopy D:\ninfer-hip-migrate\ninfer\include "%R2%\src\infer\include" /MIR /NFL /NDL /NJH /NJS /NP > nul
robocopy D:\ninfer-hip-migrate\ninfer\third_party "%R2%\src\infer\third_party" /MIR /NFL /NDL /NJH /NJS /NP > nul
robocopy D:\ninfer-hip-migrate\shim "%R2%\src\shim" /MIR /NFL /NDL /NJH /NJS /NP > nul
echo SRC_DONE
copy /y D:\ninfer-hip-migrate\build\infer_mini_nordc.exe "%R2%\bin\ninfer_mini_nordc.exe" > nul
echo BIN_DONE
for %%f in (tasks_cp8kL.txt tasks_cp32kL.txt tasks_cp64kL.txt tasks_t3kL.txt tasks_true128kL.txt tasks_fw64k.txt tasks_fw96k.txt tasks_zh_small.txt) do copy /y D:\ninfer-hip-migrate\%%f "%R2%\tasks\" > nul
echo TASKS_DONE
dir /b "%R2%"
echo SNAP_STAGE1_OK