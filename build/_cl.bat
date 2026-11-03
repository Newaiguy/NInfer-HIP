@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_cp_t.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG_cp_t.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_cp_t.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_CL_cp_t.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_cp_r.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG_cp_r.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_cp_r.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_CL_cp_r.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_cp_ft.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG_cp_ft.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_cp_ft.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_CL_cp_ft.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_cp_fr.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG_cp_fr.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_cp_fr.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_CL_cp_fr.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fn_t.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG_fn_t.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fn_t.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_CL_fn_t.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fn_r.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_CG_fn_r.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fn_r.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_CL_fn_r.txt 2>&1
echo ALLDONE