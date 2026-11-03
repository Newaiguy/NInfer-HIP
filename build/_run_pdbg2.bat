@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PDBG=1
set NINFER_NO_MTP_PROMPT=1
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set ARGS=--tasks tasks_t500.txt --ctx 4096 --max-new 1 --kv rk4v4-e8 --no-graph
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_pd_a.txt 2>&1"
for %%f in (0 1 2 3) do (
  if exist build\_pd_%%f.bin move /y build\_pd_%%f.bin build\_pda_%%f.bin >nul
  if exist build\_pq_%%f.bin move /y build\_pq_%%f.bin build\_pqa_%%f.bin >nul
)
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_pd_b.txt 2>&1"
for %%f in (0 1 2 3) do (
  if exist build\_pd_%%f.bin move /y build\_pd_%%f.bin build\_pdb_%%f.bin >nul
  if exist build\_pq_%%f.bin move /y build\_pq_%%f.bin build\_pqb_%%f.bin >nul
)
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
echo PDDONE2
