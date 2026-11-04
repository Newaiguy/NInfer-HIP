@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe > nul 2>&1
echo ===== RESTORE O2 =====
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF
python probe_rebuilt\compile_one.py ops/linear/gguf/ggml_vec_iq3_s.cu
python probe_rebuilt\swap_lib.py ops/linear/gguf/ggml_vec_iq3_s.cu
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
copy /y build\infer_mini_nordc.exe build\BASE3.exe > nul
echo ===== CLEAN ABLATION max_new=64 =====
set NINFER_EXTRA_DEFS=
for %%E in (BASE3 old6) do (
  for %%S in (none MLP) do (
    if "%%S"=="none" ( set NINFER_SKIP_MLP= ) else ( set NINFER_SKIP_MLP=1 )
    echo --- %%E skip=%%S
    python probe_rebuilt\run_capture.py build\%%E.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 64 --kv rk4v4-e8 | findstr /c:"===END"
  )
)
set NINFER_SKIP_MLP=
echo ALLDONE_RESTORE
