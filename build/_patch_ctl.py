import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
anchor="    if (item.patches.size() !=\n"
assert anchor in s
ins='''    if (std::getenv("NINFER_VISION_TRACE") != nullptr) {
        std::fprintf(stderr, "[vision-ctl] patch=%lld merged=%lld segment=%d heads=%d hidden=%d\\n",
                     static_cast<long long>(patches64), static_cast<long long>(tokens64),
                     static_cast<int>(control.segment_length),
                     static_cast<int>(config_.num_heads), static_cast<int>(config_.hidden_size));
        std::fflush(stderr);
    }
'''
s=s.replace(anchor, ins+anchor, 1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("ok")
