import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
anchor="ops::layer_norm(x, block.norm2.weight, block.norm2.bias, 1.0e-6F, h, stream);"
assert s.count(anchor)==1, s.count(anchor)
patch='''if (std::getenv("NINFER_VISION_NORM2_UNIT") != nullptr) {
                    static std::set<std::size_t> norm2_unit_fixed;
                    if (norm2_unit_fixed.insert(layer).second) {
                        const std::size_t wn2 = static_cast<std::size_t>(block.norm2.weight.ne[0]);
                        std::vector<std::uint16_t> hw(wn2), hb(wn2);
                        (void)cudaMemcpy(hw.data(), block.norm2.weight.data, wn2 * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
                        (void)cudaMemcpy(hb.data(), block.norm2.bias.data, wn2 * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
                        double sum_w = 0.0;
                        for (std::size_t i = 0; i < wn2; ++i) { std::uint32_t u = static_cast<std::uint32_t>(hw[i]) << 16; float f = 0.0F; std::memcpy(&f, &u, sizeof(float)); sum_w += f; }
                        const float unit_scale = static_cast<float>(wn2) / static_cast<float>(sum_w);
                        for (std::size_t i = 0; i < wn2; ++i) {
                            std::uint32_t u = static_cast<std::uint32_t>(hw[i]) << 16; float f = 0.0F; std::memcpy(&f, &u, sizeof(float));
                            f *= unit_scale; std::uint32_t o = 0; std::memcpy(&o, &f, sizeof(float)); hw[i] = static_cast<std::uint16_t>(o >> 16);
                            std::uint32_t ub = static_cast<std::uint32_t>(hb[i]) << 16; float fb = 0.0F; std::memcpy(&fb, &ub, sizeof(float));
                            fb *= unit_scale; std::uint32_t ob = 0; std::memcpy(&ob, &fb, sizeof(float)); hb[i] = static_cast<std::uint16_t>(ob >> 16);
                        }
                        (void)cudaMemcpy(const_cast<void*>(block.norm2.weight.data), hw.data(), wn2 * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
                        (void)cudaMemcpy(const_cast<void*>(block.norm2.bias.data), hb.data(), wn2 * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
                    }
                }
                '''
s=s.replace(anchor, patch+anchor, 1)
if "#include <set>" not in s:
    s=s.replace("#include <vector>", "#include <set>\n#include <vector>", 1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched", len(s))
