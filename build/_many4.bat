@echo off
cd /d D:\ninfer-hip-migrate
copy /y build_nordc\ninfer_hip.lib.goldbak build_nordc\ninfer_hip.lib > nul
if exist build\_many3.log del build\_many3.log
echo --- ops\linear\gguf\ggml_vec_iq1_m.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq1_m.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq1_m.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq1_s.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq1_s.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq1_s.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq2_s.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq2_s.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq2_s.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq2_xs.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq2_xs.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq2_xs.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq2_xxs.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq2_xxs.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq2_xxs.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq3_xxs.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_xxs.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_xxs.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq4_nl.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq4_nl.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq4_nl.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq4_xs.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq4_xs.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq4_xs.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q2_k.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q2_k.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q2_k.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q3_k.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q3_k.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q3_k.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q4_k.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q4_k.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q4_k.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q5_k.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q5_k.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q5_k.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q6_k.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q6_k.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q6_k.cu >> build\_many3.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q8_0.cu >> build\_many3.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q8_0.cu >> build\_many3.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q8_0.cu >> build\_many3.log 2>&1"
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo LINK_RC=%ERRORLEVEL%
copy /y build\infer_mini_nordc.exe build\probe_h5.exe > nul
echo ===H5 8K===
python probe_rebuilt\run_capture.py build\probe_h5.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===H5 96K===
python probe_rebuilt\run_capture.py build\probe_h5.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo ===H5 MTP===
python probe_rebuilt\run_capture.py build\probe_h5.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo DONE_H5
