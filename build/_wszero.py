import io
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
a="    cudaStream_t stream = ctx_.stream;\n"
assert s.count(a)==1, s.count(a)
ins='''    // The workspace is reused across requests, and the vision attention tiles read a padded tail
    // past the real token count. Leftover bytes from a previous image would land in those lanes and
    // poison the layer 0 softmax (observed as NaNs and drifting answers on the second request), so
    // the encode starts from a zeroed arena every time.
    (void)cudaMemsetAsync(backing.data, 0, layout.bytes, stream);
'''
s=s.replace(a, a+ins, 1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched")
