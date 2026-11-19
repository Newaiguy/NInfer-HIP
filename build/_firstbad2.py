import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
old='        std::size_t bad = 0; double total = 0.0;\n        for (std::size_t i = 0; i < count; ++i) {\n            std::uint32_t w = static_cast<std::uint32_t>(host[i]) << 16; float f = 0.0F;\n            std::memcpy(&f, &w, sizeof(float));\n            if (!std::isfinite(f)) { ++bad; } else { total += static_cast<double>(f); }\n        }\n'
new='        std::size_t bad = 0; double total = 0.0; std::size_t first_bad = count;\n        for (std::size_t i = 0; i < count; ++i) {\n            std::uint32_t w = static_cast<std::uint32_t>(host[i]) << 16; float f = 0.0F;\n            std::memcpy(&f, &w, sizeof(float));\n            if (!std::isfinite(f)) { if (bad == 0) { first_bad = i; } ++bad; } else { total += static_cast<double>(f); }\n        }\n'
n=s.count(old); assert n>=1, n
s=s.replace(old,new)
old2='%s nonfinite=%zu/%zu mean=%.4f\\n", tag, bad, count,'
n2=s.count(old2); assert n2>=1, n2
new2='%s nonfinite=%zu/%zu first_token=%zu mean=%.4f\\n", tag, bad, count,\n                     first_bad / static_cast<std::size_t>(config_.hidden_size),'
s=s.replace(old2,new2)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched", n, n2)
