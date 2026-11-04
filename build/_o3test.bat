@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
copy /y build\infer_mini_nordc.exe build\_preO3.exe > nul
taskkill /f /im ninfer_mini_nordc.exe > nul 2>&1
echo ===== BUILD O3 =====
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF -O3
python probe_rebuilt\compile_one.py ops/linear/gguf/ggml_vec_iq3_s.cu
python probe_rebuilt\swap_lib.py ops/linear/gguf/ggml_vec_iq3_s.cu
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
copy /y build\infer_mini_nordc.exe build\O3IQ3.exe > nul
echo ===== MEASURE =====
set NINFER_EXTRA_DEFS=
python probe_rebuilt\run_capture.py build\BASE2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8 | findstr /c:"===END"
python probe_rebuilt\run_capture.py build\O3IQ3.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8 | findstr /c:"===END"
python probe_rebuilt\run_capture.py build\O3IQ3.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8 | findstr /c:"===END"
echo ALLDONE_O3
