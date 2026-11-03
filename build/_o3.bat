@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF -O3
python probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu
python probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
set PYTHONIOENCODING=utf-8
echo ===O3 8K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3kL.txt --ctx 8192 --max-new 32 --kv rk4v4-e8
echo ===O3 96K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo DONE_O3