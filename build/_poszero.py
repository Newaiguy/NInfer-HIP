import io,re
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\frontend\processor.cpp"
s=io.open(p,encoding="utf-8").read()
i=s.find("NINFER_VISION_POS_ZERO")
print("found" if i>0 else "missing")
if i>0:
    lo=max(0,s.rfind("\n",0,i-120))
    print(repr(s[i-160:i+260]))
