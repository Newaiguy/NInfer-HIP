@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PDBG=1
set NINFER_NO_MTP_PROMPT=1
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set ARGS=--tasks tasks_t500.txt --ctx 4096 --max-new 1 --kv rk4v4-e8 --no-graph
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_pd_a.txt 2>&1"
move /y build\_pd_0.bin build\_pda_0.bin >nul
move /y build\_pd_1.bin build\_pda_1.bin >nul
move /y build\_pd_2.bin build\_pda_2.bin >nul
move /y build\_pd_3.bin build\_pda_3.bin >nul
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_pd_b.txt 2>&1"
move /y build\_pd_0.bin build\_pdb_0.bin >nul
move /y build\_pd_1.bin build\_pdb_1.bin >nul
move /y build\_pd_2.bin build\_pdb_2.bin >nul
move /y build\_pd_3.bin build\_pdb_3.bin >nul
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
echo PDDONE
