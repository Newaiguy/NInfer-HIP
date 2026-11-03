@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF
set NINFER_NORDC=1
if exist build\_many5.log del build\_many5.log
cmd /c "D:\anaconda3\python.exe build\_mk10.py >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq1_m.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq1_m.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq1_m.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq1_s.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq1_s.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq1_s.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq2_s.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq2_s.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq2_s.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq2_xs.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq2_xs.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq2_xs.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq2_xxs.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq2_xxs.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq2_xxs.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq3_xxs.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_xxs.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_xxs.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq4_nl.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq4_nl.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq4_nl.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_iq4_xs.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq4_xs.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq4_xs.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q2_k.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q2_k.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q2_k.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q3_k.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q3_k.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q3_k.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q4_k.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q4_k.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q4_k.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q5_k.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q5_k.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q5_k.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q6_k.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q6_k.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q6_k.cu >> build\_many5.log 2>&1"
echo --- ops\linear\gguf\ggml_vec_q8_0.cu >> build\_many5.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_q8_0.cu >> build\_many5.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_q8_0.cu >> build\_many5.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_many5.log 2>&1"
copy /y build\infer_mini_nordc.exe build\H13.exe > nul
echo ALLDONE5 >> build\_many5.log