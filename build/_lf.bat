@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_1.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF1.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_1.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF1.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_2.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF2.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_2.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF2.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_3.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF3.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_3.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF3.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_4.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF4.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_4.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF4.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_5.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF5.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_5.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF5.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_6.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF6.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_6.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF6.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_7.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF7.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_7.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF7.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_8.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF8.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_8.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF8.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_9.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF9.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_9.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF9.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_10.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF10.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_10.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF10.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_11.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_IF11.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ech2_11.txt -no-cnv -n 20 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LF11.txt 2>&1
echo ALLDONE