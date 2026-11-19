import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
anchor="    Tensor position_ids = layout.position_ids.bind(backing);\n"
assert s.count(anchor)==1
lam='''    const auto nan_scan = [&](const Tensor& value, const char* tag) {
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
        std::fprintf(stderr, "[vision-stage] %s nonfinite=%zu/%zu mean=%.4f\\n", tag, bad, count,
                     bad == count ? 0.0 : total / static_cast<double>(count - bad));
        std::fflush(stderr);
    };
'''
s=s.replace(anchor, lam+anchor, 1)
a1="        ops::add_bias(parameters_.patch_embedding_bias, x, stream);\n"
assert s.count(a1)==1
s=s.replace(a1, a1+"        nan_scan(x, \"embed\");\n", 1)
a2="        ops::vision_pos_embed_add(position_table, pos_indices, pos_weights, x, stream);\n"
assert s.count(a2)==1
s=s.replace(a2, a2+"        nan_scan(x, \"pos\");\n", 1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched")
