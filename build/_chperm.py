import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\frontend\processor.cpp"
s=io.open(p,encoding="utf-8").read()
a="    const auto& lut            = normalization_lut();\n"
assert s.count(a)==1
add='''    // The tower reads the three payload channels in a rotated order; the permutation below restores
    // a straight R, G, B source order and is enabled when the caller asks for it.
    int channel_source[3] = {0, 1, 2};
    if (const char* mode = std::getenv("NINFER_MEDIA_CHANNEL");
        mode != nullptr && mode[0] == 'b') {
        channel_source[0] = 2;
        channel_source[1] = 0;
        channel_source[2] = 1;
    }
'''
s=s.replace(a, a+add, 1)
b="                        3 +\n                    channel;"
assert s.count(b)==1
s=s.replace(b,"                        3 +\n                    channel_source[channel];",1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched")
