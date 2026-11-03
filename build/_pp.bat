@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_pr150.txt --ctx 8192 --max-new 24 --kv bf16 > build\_P150.txt 2>&1
echo P150_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_pr400.txt --ctx 8192 --max-new 24 --kv bf16 > build\_P400.txt 2>&1
echo P400_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_pr800.txt --ctx 8192 --max-new 24 --kv bf16 > build\_P800.txt 2>&1
echo P800_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_pr1600.txt --ctx 8192 --max-new 24 --kv bf16 > build\_P1600.txt 2>&1
echo P1600_DONE
echo ALLDONE