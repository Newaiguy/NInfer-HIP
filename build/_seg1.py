import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
old="                    control.segment_length, attended_heads, stream);\n"
assert s.count(old)==1
new="                    std::getenv(\"NINFER_VISION_SEG1\") != nullptr ? 1 : control.segment_length,\n                    attended_heads, stream);\n"
io.open(p,"w",encoding="utf-8",newline="\n").write(s.replace(old,new,1))
print("patched")
