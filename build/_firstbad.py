import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
old='        std::size_t bad = 0; double total = 0.0;\n        for (std::size_t i = 0; i < count; ++i) {\n            std::uint32_t w = static_cast<std::uint32_t>(host[i]) << 16; float f = 0.0F;\n            std::memcpy(&f, &w, sizeof(float));\n            if (!std::isfinite(f)) { ++bad; } else { total += static_cast<double>(f); }\n        }\n'
assert s.count(old)==1, s.count(old)
new='        std::size_t bad = 0; double total = 0.0; std::size_t first_bad = count;\n        for (std::size_t i = 0; i < count; ++i) {\n            std::uint32_t w = static_cast<std::uint32_t>(host[i]) << 16; float f = 0.0F;\n            std::memcpy(&f, &w, sizeof(float));\n            if (!std::isfinite(f)) { if (bad == 0) { first_bad = i; } ++bad; } else { total += static_cast<double>(f); }\n        }\n'
s=s.replace(old,new,1)
old2='        std::fprintf(stderr, "[vision-stage] %s nonfinite=%zu/%zu mean=%.4f\\n", tag, bad, count,\n                     bad == count ? 0.0 : total / static_cast<double>(count - bad));'
assert s.count(old2)==1
new2='        std::fprintf(stderr, "[vision-stage] %s nonfinite=%zu/%zu first=%zu(token %zu) mean=%.4f\\n", tag, bad, count,\n                     first_bad, first_bad == count ? 0 : first_bad / static_cast<std::size_t>(config_.hidden_size),\n                     bad == count ? 0.0 : total / static_cast<double>(count - bad));'
s=s.replace(old2,new2,1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched")
