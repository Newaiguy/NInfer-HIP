@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "What is the capital of France? Answer with one word." --ctx 1024 --max-new 16 --kv bf16 > build\_Q1.txt 2>&1
echo Q1_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 48213. Remember it. What is the secret verification code? Answer with digits only." --ctx 1024 --max-new 24 --kv bf16 > build\_Q2.txt 2>&1
echo Q2_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_tc.txt --ctx 1024 --max-new 32 --kv bf16 > build\_Q3.txt 2>&1
echo ALLDONE