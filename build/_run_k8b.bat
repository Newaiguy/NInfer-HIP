@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_KINT8_BF16=1
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_long.txt --ctx 40960 --max-new 32 --kv int8 > build\_I31k_k8b.txt 2>&1
echo k8b-31k done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_22k_instr.txt --ctx 40960 --max-new 40 --kv int8 > build\_I22k_k8b.txt 2>&1
echo k8b-22k done
set NINFER_KINT8_BF16=
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_long.txt --ctx 40960 --max-new 32 --kv int8 > build\_I31k_s8.txt 2>&1
echo s8-31k done
echo ALLDONE
