@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 48213. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 200 --kv bf16 --think > build\_Q4.txt 2>&1
echo Q4_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "Count from 1 to 10, separated by commas." --ctx 2048 --max-new 40 --kv bf16 > build\_Q5.txt 2>&1
echo Q5_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 7391. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 24 --kv bf16 > build\_Q6.txt 2>&1
echo ALLDONE