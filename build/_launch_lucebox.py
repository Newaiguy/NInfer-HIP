import subprocess, os
exe = r'D:\ninfer-hip-migrate\lucebox-eval\server\build-win\luce_server.exe'
tgt = r'D:\ninfer-hip-migrate\build\q38\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'
cmd = [exe, tgt, '--target-device', 'hip:0', '--max-ctx', '8192',
       '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0',
       '--host', '127.0.0.1', '--port', '18080']
out = open(r'D:\ninfer-hip-migrate\build\lucebox_server.log', 'wb')
env = dict(os.environ)
env['PATH'] = r'C:\Program Files\AMD\ROCm\7.2\bin;' + env.get('PATH', '')
proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env,
                        creationflags=subprocess.CREATE_NO_WINDOW)
print('launched pid', proc.pid)