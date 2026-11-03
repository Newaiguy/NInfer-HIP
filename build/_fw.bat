@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set "NINFER_ALLOC_LOG=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===F48_base===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_cp64kL.txt
echo ===F64_base===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_fw64k.txt
echo ===F64_skipattn===
set "NINFER_SKIP_ATTN_SIMT=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_fw64k.txt
set "NINFER_SKIP_ATTN_SIMT="
echo ===F96_base===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_fw96k.txt
echo ===F96_skipattn===
set "NINFER_SKIP_ATTN_SIMT=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_fw96k.txt
set "NINFER_SKIP_ATTN_SIMT="
echo ===F126_base===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_true128kL.txt
echo ===F126_skipattn===
set "NINFER_SKIP_ATTN_SIMT=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --ctx 131072 --kv rk4v4-e8 --max-new 8 --tasks tasks_true128kL.txt
echo ALLDONE_FW