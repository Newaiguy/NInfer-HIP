import os,subprocess,hashlib,time
GZ=r'D:\ninfer-hip-migrate\build\_gz'
OUT=r'D:\ninfer-hip-migrate\build_nordc'
NAME={'decode.cpp':'models_qwen3_5_program_decode.cpp.obj','draft.cpp':'models_qwen3_5_program_speculative_draft.cpp.obj'}
cands=[f for f in os.listdir(GZ) if f.endswith(('.o','.obj'))]
def stamp(p):
    try:
        d=open(p,'rb').read(8); import struct; return struct.unpack('<I',d[4:8])[0]
    except Exception: return 0
nov=[f for f in cands if time.gmtime(stamp(os.path.join(GZ,f))).tm_mon==11 and time.gmtime(stamp(os.path.join(GZ,f))).tm_mday==3]
print('NOV3',len(nov))
for f in nov: print(' ',f)