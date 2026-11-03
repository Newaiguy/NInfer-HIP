@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_lean0.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_LG2_lean0.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_lean0.txt -no-cnv -n 30 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LL2_lean0.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_lean1.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_LG2_lean1.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_lean1.txt -no-cnv -n 30 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LL2_lean1.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_lean2.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_LG2_lean2.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_lean2.txt -no-cnv -n 30 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LL2_lean2.txt 2>&1
echo ALLDONE