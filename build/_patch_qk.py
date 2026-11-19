import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
anchor="                ops::packed_softmax_attention(\n"
assert s.count(anchor)==1
ins='''                if (std::getenv("NINFER_VISION_TRACE") != nullptr && layer < 2) {
                    (void)cudaStreamSynchronize(stream);
                    for (int which = 0; which < 2; ++which) {
                        const Tensor& src = which == 0 ? q : k;
                        const std::size_t cnt = static_cast<std::size_t>(src.ne[0]) * static_cast<std::size_t>(src.ne[1]);
                        std::vector<std::uint16_t> hq(cnt);
                        (void)cudaMemcpy(hq.data(), src.data, cnt * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
                        double sm = 0.0, sq = 0.0;
                        for (std::size_t i = 0; i < cnt; ++i) { std::uint32_t w = static_cast<std::uint32_t>(hq[i]) << 16; float f = 0.0F; std::memcpy(&f, &w, sizeof(float)); sm += f; sq += static_cast<double>(f) * static_cast<double>(f); }
                        const double mm = sm / static_cast<double>(cnt);
                        std::fprintf(stderr, "[vision-qk] layer=%zu %s mean=%.5f std=%.5f\\n", layer, which == 0 ? "q" : "k", mm, std::sqrt(sq / static_cast<double>(cnt) - mm * mm));
                    }
                    std::fflush(stderr);
                }
'''
s=s.replace(anchor, ins+anchor, 1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("ok")
