@echo off
cd /d D:\ninfer-hip-migrate
set LL=D:\Qwen3-27B-Deploy-migrate\llama-hip-official\llama-completion.exe
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
echo ===LL_ctx81920_t3k===
%LL% -m %M% -f build\p_t3k.txt -no-cnv -n 64 --temp 0 --top-k 1 -c 81920 -ngl 99 -ctk q4_0 -ctv q4_0 -fa on --no-warmup --no-display-prompt
echo ALLDONE_LLC