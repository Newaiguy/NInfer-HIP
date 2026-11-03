@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp0.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG0.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp0.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LG0.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp1.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG1.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp1.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LG1.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp2.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG2.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp2.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LG2.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp3.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG3.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp3.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LG3.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp4.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG4.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp4.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LG4.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp5.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG5.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_comp5.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LG5.txt 2>&1
echo ALLDONE