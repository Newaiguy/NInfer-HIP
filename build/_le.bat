@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:/ninfer-hip-migrate/build\p_echo0.txt --ids --no-bos --log-disable > D:/ninfer-hip-migrate/build\_IE0.txt 2>&1
llama-completion.exe -m %M% -f D:/ninfer-hip-migrate/build\p_echo0.txt -no-cnv -n 24 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:/ninfer-hip-migrate/build\_LE0.txt 2>&1
echo L_0_DONE
llama-tokenize.exe -m %M% -f D:/ninfer-hip-migrate/build\p_echo12.txt --ids --no-bos --log-disable > D:/ninfer-hip-migrate/build\_IE12.txt 2>&1
llama-completion.exe -m %M% -f D:/ninfer-hip-migrate/build\p_echo12.txt -no-cnv -n 24 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:/ninfer-hip-migrate/build\_LE12.txt 2>&1
echo L_12_DONE
llama-tokenize.exe -m %M% -f D:/ninfer-hip-migrate/build\p_echo24.txt --ids --no-bos --log-disable > D:/ninfer-hip-migrate/build\_IE24.txt 2>&1
llama-completion.exe -m %M% -f D:/ninfer-hip-migrate/build\p_echo24.txt -no-cnv -n 24 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:/ninfer-hip-migrate/build\_LE24.txt 2>&1
echo L_24_DONE
llama-tokenize.exe -m %M% -f D:/ninfer-hip-migrate/build\p_echo36.txt --ids --no-bos --log-disable > D:/ninfer-hip-migrate/build\_IE36.txt 2>&1
llama-completion.exe -m %M% -f D:/ninfer-hip-migrate/build\p_echo36.txt -no-cnv -n 24 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:/ninfer-hip-migrate/build\_LE36.txt 2>&1
echo L_36_DONE
echo ALLDONE