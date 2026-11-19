import io
p=r"D:\ninfer-hip-migrate\ninfer\apps\serve_mini\main.cpp"
s=io.open(p,encoding="utf-8").read()
a="    req_opts.execution.requested_output_tokens = max_tokens;"
assert s.count(a)==1, s.count(a)
s=s.replace(a, a+"\n    req_opts.execution.allow_prefix_reuse = false;", 1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched")
