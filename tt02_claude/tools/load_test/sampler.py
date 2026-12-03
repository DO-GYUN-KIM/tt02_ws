# 프로세스별 CPU(%, 100 = 1코어)·메모리(RSS MB) 1초 간격 기록. 사용: python3 sampler.py out.csv
import sys, time, os, psutil
def label(p):
    try: c = p.cmdline()
    except Exception: return None
    for a in c:
        if a.startswith('__node:='): return a[8:]
    for a in c[1:3] if c and 'python' in os.path.basename(c[0]) else []:
        if a.endswith('.py'): return os.path.basename(a)[:-3] + ('_' + c[c.index(a) + 1] if os.path.basename(a) in ('mission_proxy.py', 'trt_node.py') and len(c) > c.index(a) + 1 else '')
    return (os.path.basename(c[0]) if c else p.name()) + (' ' + c[1] if len(c) > 1 and c[0].endswith('ros2') else '')
f = open(sys.argv[1], 'w'); f.write('t,pid,label,cpu,rss_mb\n')
procs = {}
while True:
    t = time.time()
    for p in psutil.process_iter():
        if p.pid not in procs:
            procs[p.pid] = p
            try: p.cpu_percent(None)
            except Exception: pass
    for pid, p in list(procs.items()):
        try:
            cpu = p.cpu_percent(None); rss = p.memory_info().rss / 2**20
            if cpu > 0.05 or rss > 20: f.write(f'{t:.1f},{pid},{label(p)},{cpu:.1f},{rss:.1f}\n')
        except Exception: procs.pop(pid, None)
    f.flush(); time.sleep(1.0 - (time.time() - t) % 1.0)
