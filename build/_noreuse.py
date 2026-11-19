import io
p=r"D:\ninfer-hip-migrate\ninfer\apps\serve_mini\main.cpp"
s=io.open(p,encoding="utf-8").read()
anchor="request_options.execution.requested_output_tokens"
i=s.find(anchor)
assert i>0, i
line_end=s.find("\n", i)
ins="\n    request_options.execution.allow_prefix_reuse = false;"
s=s[:line_end+1]+ins+s[line_end+1:]
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched")
