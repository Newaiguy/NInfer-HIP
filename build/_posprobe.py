import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
old="        copy_host(control.position_table_weights.data(), pos_weights, stream);\n"
assert s.count(old)==1
ins='''        if (std::getenv("NINFER_VISION_NAN") != nullptr) {
            const auto& ix = control.position_table_indices;
            const auto& wt = control.position_table_weights;
            std::int32_t lo = ix.empty() ? 0 : ix.front();
            std::int32_t hi = lo; double wsum = 0.0;
            for (const std::int32_t v : ix) { lo = std::min(lo, v); hi = std::max(hi, v); }
            for (const float v : wt) { wsum += static_cast<double>(v); }
            std::fprintf(stderr, "[vision-pos] idx=%d..%d table=%d weights=%zu wsum=%.3f\\n", lo, hi,
                         static_cast<int>(config_.num_position_embeddings), wt.size(), wsum);
            std::fflush(stderr);
        }
'''
io.open(p,"w",encoding="utf-8",newline="\n").write(s.replace(old, old+ins, 1))
print("patched")
