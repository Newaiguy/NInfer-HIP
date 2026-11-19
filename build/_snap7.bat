@echo off
set SNAP=D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r7
robocopy D:\ninfer-hip-migrate\ninfer\src %SNAP%\src\infer\src /MIR /NFL /NDL /NJH /NJS /NP > nul
robocopy D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution %SNAP%\src\infer\src\models\qwen3_5\execution /MIR /NFL /NDL /NJH /NJS /NP > nul
copy /y D:\ninfer-hip-migrate\build\infer_mini_nordc.exe %SNAP%\bin\ninfer_mini_nordc.exe > nul
echo SNAP_SYNC_DONE
