@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ben300.txt -no-cnv -n 64 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LC3.txt 2>&1
echo LC3_DONE
echo ALLDONE