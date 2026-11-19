import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
old='"[vision-nan] layer=%zu %s nonfinite=%zu/%zu mean=%.4f\\n", current_layer, tag, bad, count,'
assert s.count(old)==1
new='"[vision-nan] layer=%zu %s nonfinite=%zu/%zu first_token=%zu mean=%.4f\\n", current_layer, tag, bad, count,\n                 first_bad / static_cast<std::size_t>(config_.hidden_size),'
io.open(p,"w",encoding="utf-8",newline="\n").write(s.replace(old,new,1))
print("patched")
