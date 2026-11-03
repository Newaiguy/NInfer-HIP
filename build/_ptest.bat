@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == A 16km prompt-decode (DECODE_WMMA=0)
set NINFER_DECODE_WMMA=0
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 10 --kv bf16 > build\_P_16km_pd.txt 2>&1
set NINFER_DECODE_WMMA=
echo == B 16km ATTN_SIMT=0 (wmma cached)
set NINFER_ATTN_SIMT=0
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 10 --kv bf16 > build\_P_16km_wm.txt 2>&1
set NINFER_ATTN_SIMT=
echo == C llama 16km
D:\Qwen3-27B-Deploy-migrate\llama-hip-official\llama-completion.exe -m S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf -f build\lp_16km.txt -no-cnv -n 16 --temp 0 --top-k 1 -c 32768 -ngl 99 --no-warmup --no-display-prompt > build\_P_16km_llama.txt 2>&1
echo ALLDONE