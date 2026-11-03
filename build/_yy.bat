@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --ids build\_ID_pre48.txt --ctx 4096 --max-new 40 --kv bf16 > build\_Y48.txt 2>&1
echo Y48_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --ids build\_ID_pre96.txt --ctx 4096 --max-new 40 --kv bf16 > build\_Y96.txt 2>&1
echo Y96_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --ids build\_ID_pre144.txt --ctx 4096 --max-new 40 --kv bf16 > build\_Y144.txt 2>&1
echo Y144_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --ids build\_ID_pre200.txt --ctx 4096 --max-new 40 --kv bf16 > build\_Y200.txt 2>&1
echo Y200_DONE
echo ALLDONE