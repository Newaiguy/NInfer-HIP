import io,json,glob,os
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\frontend\processor.cpp"
s=io.open(p,encoding="utf-8").read()
if "NINFER_BUILD_MARKER" not in s:
    a="        const bool pos_zero  = zero_env == nullptr || zero_env[0] != '0';"
    assert s.count(a)==1
    s=s.replace(a, a+'\n        if (std::getenv("NINFER_BUILD_MARKER") != nullptr) { std::fprintf(stderr, "[vision-build] marker v1\\n"); }', 1)
    io.open(p,"w",encoding="utf-8",newline="\n").write(s)
    print("marker added")
for f in glob.glob(r"D:\ninfer-hip-migrate\build\_req_*.json"):
    d=json.load(io.open(f,encoding="utf-8"))
    d["max_tokens"]=80
    io.open(f,"w",encoding="utf-8").write(json.dumps(d))
print("max_tokens=80")
