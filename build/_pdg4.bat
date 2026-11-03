@echo off
cd /d D:\ninfer-hip-migrate
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set PYTHONIOENCODING=utf-8
set NINFER_PDBG=1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
if not exist build\_pd4\A mkdir build\_pd4\A
if not exist build\_pd4\B mkdir build\_pd4\B
if not exist build\_pd4\C mkdir build\_pd4\C
del /q build\_pd4\A\*.bin 2>nul
del /q build\_pd4\B\*.bin 2>nul
del /q build\_pd4\C\*.bin 2>nul
del /q build\_pd_*.bin build\_pq_*.bin 2>nul

echo === RUN1 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv rk4v4-e8 --no-graph > build\_S1.txt 2>&1
move /y build\_pd_0.bin build\_pd4\A\ >nul 2>&1
move /y build\_pq_0.bin build\_pd4\A\ >nul 2>&1
echo RUN1 done

echo === RUN2 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv rk4v4-e8 --no-graph > build\_S2.txt 2>&1
move /y build\_pd_0.bin build\_pd4\B\ >nul 2>&1
move /y build\_pq_0.bin build\_pd4\B\ >nul 2>&1
echo RUN2 done

echo === RUN3 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv rk4v4-e8 --no-graph > build\_S3.txt 2>&1
move /y build\_pd_0.bin build\_pd4\C\ >nul 2>&1
move /y build\_pq_0.bin build\_pd4\C\ >nul 2>&1
echo RUN3 done
echo ALLDONE
