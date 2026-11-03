import subprocess, collections, time, sys
# sample GPU engine utilization per pid for 240s
def sample():
    out = subprocess.run(["powershell","-NoProfile","-Command",
        "(Get-Counter '\\GPU Engine(*)\\Utilization Percentage').CounterSamples | ForEach-Object { \"$($_.InstanceName) $($_.CookedValue)\" }"],
        capture_output=True, text=True)
    rows = {}
    for line in out.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) != 2: continue
        inst, val = parts[0], parts[1]
        try: v = float(val)
        except: continue
        if v <= 0: continue
        # instance name like pid_1234_luid_0x00000000_0x0000C8B6_phys_0_eng_0_engtype_3D
        pid = None
        for tok in inst.split('_'):
            pass
        segs = inst.split('_')
        for i, s in enumerate(segs):
            if s == 'pid' and i+1 < len(segs):
                pid = segs[i+1]
        eng = 'other'
        for i, s in enumerate(segs):
            if s == 'engtype' and i+1 < len(segs):
                eng = segs[i+1]
        rows[(pid, eng)] = rows.get((pid, eng), 0.0) + v
    return rows

acc = collections.Counter()
n = 0
end = time.time() + 240
while time.time() < end:
    try:
        rows = sample()
        for k, v in rows.items(): acc[k] += v
        n += 1
    except Exception as e:
        print("ERR", e)
    time.sleep(3)
print("samples", n)
tot = sum(acc.values())
for (pid, eng), v in acc.most_common(12):
    print("%-8s %-10s %8.1f %%" % (pid, eng, v / max(n,1)))
