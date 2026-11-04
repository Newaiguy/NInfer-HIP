
import collections,struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
d=open(p,"rb").read(4_000_000)
print("magic",d[:4])
# count iq3_s-ish: just look for type enum hints in first MB
