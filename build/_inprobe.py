import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
old="        copy_host(item.patches.data(), patch_bf16, stream);\n"
assert s.count(old)==1
ins='''        if (std::getenv("NINFER_VISION_NAN") != nullptr) {
            (void)cudaStreamSynchronize(stream);
            const std::size_t np = static_cast<std::size_t>(patch_bf16.ne[0]) * static_cast<std::size_t>(patch_bf16.ne[1]);
            std::vector<std::uint16_t> hp(np);
            (void)cudaMemcpy(hp.data(), patch_bf16.data, np * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
            std::size_t bad = 0;
            for (std::size_t i = 0; i < np; ++i) {
                std::uint32_t w = static_cast<std::uint32_t>(hp[i]) << 16; float f = 0.0F;
                std::memcpy(&f, &w, sizeof(float));
                if (!std::isfinite(f)) { ++bad; }
            }
            std::fprintf(stderr, "[vision-in] patch_nonfinite=%zu/%zu\\n", bad, np); std::fflush(stderr);
        }
'''
io.open(p,"w",encoding="utf-8",newline="\n").write(s.replace(old, old+ins, 1))
print("patched")
