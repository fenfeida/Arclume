from pathlib import Path
import ctypes
import json
import os
import re
import subprocess
import threading
import time
from .download import WIN, ROOT, ONE

PLATFORM = ROOT/("windows" if WIN else "linux")
RUNTIME = PLATFORM/("runtime" if WIN else "build")
PROBE = RUNTIME/("devices.exe" if WIN else "devices")
SERVER = RUNTIME/("arclume.exe" if WIN else "xenithium-server")
BASE = json.loads((ROOT/"arc/base.json").read_bytes())
FLAGS = subprocess.CREATE_NO_WINDOW if WIN else 0
GIB = 1024**3

def environment():
    env={k:v for k,v in os.environ.items() if not k.startswith(('ARCLUME_','XEN_','Q4_','S842_'))}
    for k in ('ZE_AFFINITY_MASK','SYCL_DEVICE_FILTER','LD_PRELOAD','UR_L0_USE_IMMEDIATE_COMMANDLISTS',
              'SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS','CFEFusedEUDispatch','ForceKernelPreemptionMode','ForcePreemptionMode'):
        env.pop(k,None)
    env.update(BASE['env'])
    if WIN:
        env['PATH']=os.pathsep.join(map(str,[ONE/'Library/bin',ONE/'Library/bin/compiler',ONE/'bin',env['PATH']]))
    else:
        env['LD_LIBRARY_PATH']=os.pathsep.join(filter(None,[str(RUNTIME),env.get('LD_LIBRARY_PATH')]))
    return env

def parse_devices(raw):
    found=[]
    for i,row in enumerate(x for x in raw.splitlines() if x.startswith("vendor=")):
        m=re.fullmatch(r'vendor=8086 device=56a0 api=0 pci=0 bus=(\d+) LUID=([0-9a-fA-F]{16}) mem=(\d+)',row.strip())
        if m and int(m[3])>=15*GIB:
            found.append(dict(bus=int(m[1]),index=i,luid=m[2][:8]+":"+m[2][8:],total=round(int(m[3])/GIB,2)))
    return found

def choose(cards,buses):
    selected=[c for c in cards if buses is None or c['bus'] in buses]
    if len(selected)!=2 or len({c['bus'] for c in selected})!=2:
        raise ValueError("需要两张 16 GB A770。检测到的 PCI 总线（十进制）为 "
                         +(', '.join(str(c['bus'])for c in cards) or '无')+"。多卡请使用 --gpus 3,7 指定两张卡")
    return sorted(selected,key=lambda d:d['bus'])

def probe(env):
    if not PROBE.is_file():
        raise RuntimeError("还未构建引擎，请按 README 运行构建命令")
    proc=subprocess.run([str(PROBE)],env=env,cwd=RUNTIME,capture_output=True,timeout=45,creationflags=FLAGS)
    if proc.returncode:
        raise RuntimeError(f"设备检测失败 ({proc.returncode})。请检查 Intel 驱动、Level Zero 和 oneAPI 环境")
    return parse_devices(proc.stdout.decode('utf-8','replace'))

def devices(buses):
    env=environment()
    chosen=choose(probe(env),buses)
    env['ONEAPI_DEVICE_SELECTOR']="level_zero:"+','.join(str(c['index'])for c in chosen)
    checked=probe(env)
    if sorted((c['bus'],c['luid'])for c in checked)!=[(c['bus'],c['luid'])for c in chosen]:
        raise RuntimeError("Level Zero 设备选择复核不一致")
    env["ARCLUME_PAIR"]=','.join(str(c['bus']) for c in chosen)
    return chosen,env

def read_number(p,scale):
    try:return round(int(p.read_text().strip())/scale,2)
    except (OSError,ValueError):return None

def linux_engine_memory(pid,bus):
    """Sum resident local buffers per DRM client, deduplicating duplicated FDs."""
    if pid is None:return None
    clients={}
    folder=Path('/proc')/str(pid)/'fdinfo'
    try:
        for f in folder.iterdir():
            try:lines=f.read_text().splitlines()
            except OSError:continue
            fields={k.strip():v.strip() for line in lines if ':' in line for k,v in [line.split(':',1)]}
            if fields.get('drm-pdev')!=f'0000:{bus:02x}:00.0':continue
            ident=fields.get('drm-client-id')
            if not ident or ident in clients:continue
            vals=[]
            for k,v in fields.items():
                if re.fullmatch(r'drm-resident-(local|vram)\d*',k):
                    m=re.fullmatch(r'(\d+)\s+(KiB|MiB|bytes|B)',v)
                    if m:vals.append(int(m[1])*{'KiB':1024,'MiB':1024**2,'bytes':1,'B':1}[m[2]])
            if vals:clients[ident]=sum(vals)
    except OSError:return None
    return round(sum(clients.values())/GIB,2) if clients else None

class Monitor:
    def __init__(self,cards,env):
        self.cards=cards
        self.pid=None
        self.latest={}
        self.env=env
        self.procs=[]
        self.memory=None
        self.stopping=False
        self.pci={}
        if WIN:
            from windows.tools.vram import AdapterMemory
            try:self.memory=AdapterMemory([(c['bus'],c['luid'])for c in cards])
            except OSError:pass
            try:
                for card in cards:
                    p=subprocess.Popen([str(RUNTIME/'sensor.exe'),card['luid'],'5000000'],env=env,stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL,creationflags=FLAGS)
                    self.procs.append(p)
                    threading.Thread(target=self.poll,args=(card,p),daemon=True).start()
            except Exception:
                self.close()
                raise
        else:
            for c in cards:
                pci=Path('/sys/bus/pci/devices')/f"0000:{c['bus']:02x}:00.0"
                self.pci[c['bus']]=(pci, next((pci/'hwmon').glob('hwmon*'),None))
    def poll(self,card,p):
        previous=None
        for line in p.stdout:
            if self.stopping:return
            try:
                fields=line.decode().strip().split(',')
                if fields[0]!=card['luid']:continue
                t,mhz,temp,vram,rpm,joules=map(float,fields[1:7])
                watts=None
                if previous and t>previous[0]:
                    w=(joules-previous[1])/(t-previous[0])
                    if 0<=w<=450:watts=round(w,1)
                previous=t,joules
                if 0<temp<140 and 0<vram<140:
                    self.latest[card['bus']]=(time.monotonic(),dict(temp=temp,vram=vram,mhz=mhz,watts=watts))
            except (UnicodeError,ValueError):continue
    def snap(self):
        rows=[]
        try:mem=self.memory.sample() if self.memory else {}
        except OSError:mem={}
        for card in self.cards:
            b=card['bus']
            data={'bus':b,'total':card['total']}
            if WIN:
                ts,recent=self.latest.get(b,(0,{}))
                if time.monotonic()-ts<10:data.update(recent)
                used=mem.get(b,{}).get('dedicated_mib')
                if used is not None:data['used']=round(used/1024,2)
            else:
                pci,hw=self.pci[b]
                data['used']=read_number(pci/'mem_info_vram_used',GIB)
                if data['used'] is None and self.pid is not None:
                    data['used']=linux_engine_memory(self.pid,b)
                    data['engineOnly']=True
                for freq in ('drm/card*/gt/gt0/rps_cur_freq_mhz','drm/card*/gt_cur_freq_mhz','tile0/gt*/freq0/cur_freq'):
                    file=next(pci.glob(freq),None)
                    if file:
                        data['mhz']=read_number(file,1)
                        break
                if hw:
                    data.update(temp=read_number(hw/'temp1_input',1000),
                                watts=read_number(hw/'power1_input',1e6))
                    energy=read_number(hw/'energy1_input',1)
                    if energy is not None:
                        t=time.monotonic()
                        if b in self.latest:
                            prev,e=self.latest[b]
                            if t-prev>.05 and energy>=e:
                                data['watts']=round((energy-e)/(t-prev)/1e6,1)
                        self.latest[b]=t,energy
            rows.append(data)
        return rows
    def close(self):
        self.stopping=True
        for p in self.procs:
            if p.poll() is None:p.terminate()
            p.wait(timeout=8)
        if self.memory:self.memory.close()

class PairLock:
    def __init__(self,cards):
        self.lock=None
        if WIN:
            k=ctypes.WinDLL('kernel32',use_last_error=True)
            k.CreateMutexW.restype=ctypes.c_void_p
            k.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p]
            k.CloseHandle.argtypes=[ctypes.c_void_p]
            self.k=k
            key='_'.join(f"{c['bus']:02d}"for c in cards)
            ctypes.set_last_error(0)
            h=k.CreateMutexW(None,False,'Local\\S842_Windows_TP2_'+key)
            if not h or ctypes.get_last_error()==183:
                if h:k.CloseHandle(h)
                raise RuntimeError('双卡已被其他 S842 任务占用，请稍后重试')
            self.lock=h
        else:
            import fcntl
            path=Path(os.environ.get('XDG_RUNTIME_DIR',Path.home()))/'.arclume-a770.lock'
            self.lock=path.open('a')
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def close(self):
        if self.lock:
            if WIN:self.k.CloseHandle(self.lock)
            else:self.lock.close()
            self.lock=None

def stop_process(proc):
    if proc.poll() is not None:return
    if WIN:
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        htype=ctypes.c_void_p
        k.OpenEventW.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_wchar_p]
        k.OpenEventW.restype=htype
        k.SetEvent.argtypes=k.CloseHandle.argtypes=[htype]
        h=k.OpenEventW(2,False,'Local\\S842_Stop_'+str(proc.pid))
        if h:
            try:k.SetEvent(h)
            finally:k.CloseHandle(h)
    else:
        import signal
        proc.send_signal(signal.SIGINT)
