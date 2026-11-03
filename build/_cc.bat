@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cl300.txt --ctx 8192 --max-new 24 --kv bf16 > build\_C300.txt 2>&1
echo C300_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cl500.txt --ctx 8192 --max-new 24 --kv bf16 > build\_C500.txt 2>&1
echo C500_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cl1000.txt --ctx 8192 --max-new 24 --kv bf16 > build\_C1000.txt 2>&1
echo C1000_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cl2000.txt --ctx 8192 --max-new 24 --kv bf16 > build\_C2000.txt 2>&1
echo C2000_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cl4000.txt --ctx 8192 --max-new 24 --kv bf16 > build\_C4000.txt 2>&1
echo C4000_DONE
echo ALLDONE