@echo off
cd /d D:\ninfer-hip-migrate
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
timeout /t 2 >nul
set PYTHONIOENCODING=utf-8
set NINFER_PDBG=1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
if not exist build\_pdx\A mkdir build\_pdx\A
if not exist build\_pdx\B mkdir build\_pdx\B
del /q build\_pdx\A\*.bin 2>nul
del /q build\_pdx\B\*.bin 2>nul
del /q build\_pd_*.bin build\_pq_*.bin 2>nul

echo === RUN1 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv int8 --no-graph > build\_Q1.txt 2>&1
move /y build\_pd_0.bin build\_pdx\A\ >nul 2>&1
move /y build\_pd_1.bin build\_pdx\A\ >nul 2>&1
move /y build\_pd_2.bin build\_pdx\A\ >nul 2>&1
move /y build\_pq_0.bin build\_pdx\A\ >nul 2>&1
echo RUN1 done

echo === RUN2 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv int8 --no-graph > build\_Q2.txt 2>&1
move /y build\_pd_0.bin build\_pdx\B\ >nul 2>&1
move /y build\_pd_1.bin build\_pdx\B\ >nul 2>&1
move /y build\_pd_2.bin build\_pdx\B\ >nul 2>&1
move /y build\_pq_0.bin build\_pdx\B\ >nul 2>&1
echo RUN2 done

echo === RUN3 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 16 --kv int8 --no-graph > build\_Q3.txt 2>&1
if not exist build\_pdx\C mkdir build\_pdx\C
del /q build\_pdx\C\*.bin 2>nul
move /y build\_pd_0.bin build\_pdx\C\ >nul 2>&1
move /y build\_pq_0.bin build\_pdx\C\ >nul 2>&1
echo RUN3 done
echo ALLDONE
