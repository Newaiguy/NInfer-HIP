@echo off
setlocal
set LL=D:\Qwen3-27B-Deploy-migrate\llama-hip-official\llama-completion.exe
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
cd /d D:\ninfer-hip-migrate
echo ===VERBOSE_OFFLOAD===
%LL% -m %M% -f build\p_ben300.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt -ctk q4_0 -ctv q4_0 -fa on --verbose
echo VERBOSE_RC=%ERRORLEVEL%
echo ===AR_H_t3kL_ctx8192===
set PYTHONIOENCODING=utf-8
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3kL.txt --ctx 8192 --max-new 100 --kv rk4v4-e8
echo ===AR_I_cp32kL_ctx49152===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp32kL.txt --ctx 49152 --max-new 100 --kv rk4v4-e8
echo ALLDONE_AR2