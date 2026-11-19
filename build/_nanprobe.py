import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
loop="    for (std::size_t layer = 0; layer < parameters_.layers.size(); ++layer) {"
assert s.count(loop)==1, s.count(loop)
lam='''    const auto check_nan = [&](const Tensor& value, std::size_t current_layer, const char* tag) {
        if (std::getenv("NINFER_VISION_NAN") == nullptr) { return; }
        (void)cudaStreamSynchronize(stream);
        const std::size_t count = static_cast<std::size_t>(value.ne[0]) * static_cast<std::size_t>(value.ne[1]);
        std::vector<std::uint16_t> host(count);
        (void)cudaMemcpy(host.data(), value.data, count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
        std::size_t bad = 0; double total = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            std::uint32_t w = static_cast<std::uint32_t>(host[i]) << 16; float f = 0.0F;
            std::memcpy(&f, &w, sizeof(float));
            if (!std::isfinite(f)) { ++bad; } else { total += static_cast<double>(f); }
        }
        std::fprintf(stderr, "[vision-nan] layer=%zu %s nonfinite=%zu/%zu mean=%.4f\\n", current_layer, tag, bad, count, bad == count ? 0.0 : total / static_cast<double>(count - bad));
        std::fflush(stderr);
    };
'''
s=s.replace(loop, lam+loop, 1)
a1="            ops::residual_add(projected, x, stream);\n"
assert s.count(a1)==1
s=s.replace(a1, a1+"            check_nan(x, layer, \"attn\");\n",1)
a2="            ops::residual_add(down, x, stream);\n"
assert s.count(a2)==1, s.count(a2)
s=s.replace(a2, a2+"            check_nan(x, layer, \"mlp\");\n",1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched")
