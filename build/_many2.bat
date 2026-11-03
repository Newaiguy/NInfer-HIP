@echo off
cd /d D:\ninfer-hip-migrate
taskkill /F /IM ninfer_mini_nordc.exe > nul 2>&1
taskkill /F /IM infer_mini_nordc.exe > nul 2>&1
del /q build_nordc\'*.obj > nul 2>&1
echo --- ops\attn_input_proj\q8\q8_attn_input_gemm_splitk.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\attn_input_proj\q8\q8_attn_input_gemm_splitk.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\attn_input_proj\q8\q8_attn_input_gemm_splitk.cu >> build\_many2.log 2>&1"
echo --- ops\attn_input_proj\q8\q8_dflash2_attn_input.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\attn_input_proj\q8\q8_dflash2_attn_input.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\attn_input_proj\q8\q8_dflash2_attn_input.cu >> build\_many2.log 2>&1"
echo --- ops\gdn_input_proj\q8\q8_gdn_input_gemm_splitk.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\gdn_input_proj\q8\q8_gdn_input_gemm_splitk.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\gdn_input_proj\q8\q8_gdn_input_gemm_splitk.cu >> build\_many2.log 2>&1"
echo --- ops\linear_add\q8\q8_linear_add_gemm_splitk.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear_add\q8\q8_linear_add_gemm_splitk.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear_add\q8\q8_linear_add_gemm_splitk.cu >> build\_many2.log 2>&1"
echo --- ops\linear_swiglu\q8\q8_linear_swiglu_gemm_splitk.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear_swiglu\q8\q8_linear_swiglu_gemm_splitk.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear_swiglu\q8\q8_linear_swiglu_gemm_splitk.cu >> build\_many2.log 2>&1"
echo --- ops\linear_swiglu\q8\q8_dflash2_linear_swiglu.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear_swiglu\q8\q8_dflash2_linear_swiglu.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear_swiglu\q8\q8_dflash2_linear_swiglu.cu >> build\_many2.log 2>&1"
echo --- ops\linear_pair\q8\q8_pair_gemm_splitk.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear_pair\q8\q8_pair_gemm_splitk.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear_pair\q8\q8_pair_gemm_splitk.cu >> build\_many2.log 2>&1"
echo --- ops\linear_topk\q8_m64.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear_topk\q8_m64.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear_topk\q8_m64.cu >> build\_many2.log 2>&1"
echo --- ops\linear_topk\q8.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear_topk\q8.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear_topk\q8.cu >> build\_many2.log 2>&1"
echo --- ops\context_kv_materialize\materialize.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\context_kv_materialize\materialize.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\context_kv_materialize\materialize.cu >> build\_many2.log 2>&1"
echo --- ops\dynamic_grouped_conv\q8\q8_dynamic_grouped_conv_add_materialized.cu >> build\_many2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\dynamic_grouped_conv\q8\q8_dynamic_grouped_conv_add_materialized.cu >> build\_many2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\dynamic_grouped_conv\q8\q8_dynamic_grouped_conv_add_materialized.cu >> build\_many2.log 2>&1"
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_many2.log 2>&1"
echo MANY2_DONE >> build\_many2.log