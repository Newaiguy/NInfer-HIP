import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\frontend\processor.cpp"
s=io.open(p,encoding="utf-8").read()
a="        const bool pos_zero  = zero_env != nullptr && zero_env[0] == '1';"
assert s.count(a)==1
s=s.replace(a,"        const bool pos_zero  = zero_env == nullptr || zero_env[0] != '0';",1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched")
