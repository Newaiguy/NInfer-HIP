import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\frontend\processor.cpp"
s=io.open(p,encoding="utf-8").read()
old="""        std::size_t index = run.tokens.begin;
        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x, ++index) {
                set(0, index, current);
                set(1, index, current + y);
                set(2, index, current + x);
                maximum = std::max({maximum, current, current + y, current + x});"""
new="""        // The height/width axes of the multimodal RoPE are relative to the image itself: the text
        // cursor only seeds the temporal axis. Anchoring them on the cursor shifted every vision
        // token by the prefix length and left the tower able to see tone but not layout.
        const char* zero_env = std::getenv("NINFER_VISION_POS_ZERO");
        const bool pos_zero  = zero_env != nullptr && zero_env[0] == '1';
        const std::int32_t hw_base = pos_zero ? 0 : current;
        std::size_t index = run.tokens.begin;
        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x, ++index) {
                set(0, index, current);
                set(1, index, hw_base + y);
                set(2, index, hw_base + x);
                maximum = std::max({maximum, current, hw_base + y, hw_base + x});"""
assert s.count(old)==1
io.open(p,"w",encoding="utf-8",newline="\n").write(s.replace(old,new,1))
print("patched")
