"""One process, one model, one pair. No system-wide settings."""
import json
import os
import re
import signal
import subprocess
import threading
import time
import socket
from . import download as dl
from .hardware import BASE, ROOT, RUNTIME, SERVER, WIN, FLAGS, devices, Monitor, PairLock, stop_process
from .client import generate
from .thinking import engine_options
from .dialogue import Counter, messages

DEFAULT=dict(ctx=32768,threads=6,temperature=0.6,top_p=0.95,top_k=20,limit=1024)
def validate(values):
    if not isinstance(values,dict) or set(values)!=set(DEFAULT):
        raise ValueError('配置字段不完整')
    for name,a,b in [('ctx',4096,262144),('threads',2,32),('temperature',0,2),
                     ('top_p',.05,1),('top_k',1,100),('limit',1,8192)]:
        n=values[name]
        allowed=(int,float) if name in ('temperature','top_p') else (int,)
        if type(n) not in allowed or not a<=n<=b:
            raise ValueError('参数超出范围 · '+name)
    if values['ctx'] not in [4096,8192,16384,32768,65536,131072,262144] or values['limit']>=values['ctx']:
        raise ValueError('请输入支持的上下文长度，输出上限须小于窗口容量')
    return dict(values)

def command(env,config,draft,port):
    cfg=validate(config)
    x=dict(env)
    args=[a.format(target=str(dl.MODELS/'bl-q4'),drafter=str(dl.MODELS/draft),
                   ctx=cfg['ctx'],threads=cfg['threads'],port=port) for a in BASE['args']]
    if WIN:
        params=json.loads((ROOT/'windows/profiles/verified250.json').read_bytes())
        x.update(params['env'])
        # The optional early read helper is specific to the private desktop launcher.
        x.pop('S842_BOOT_CACHE_MIB',None)
        for k,v in params['opts'].items():args.extend(['--'+k,v])
    else:
        plugins=json.loads((ROOT/'linux/overlays.json').read_bytes())['plugins']
        paths=[RUNTIME/f'lib{name}.so' for name in plugins]
        for p in paths:
            if not p.is_file():raise RuntimeError("缺少 Linux 组件 "+p.name)
        if re.search(r'[:\s]',str(RUNTIME)):raise RuntimeError("Linux 源码路径不能含空白或冒号")
        x['LD_PRELOAD']=':'.join(map(str,paths))
    x['OMP_NUM_THREADS']=str(cfg['threads'])
    if '--thinking-budget' not in args and '--thinking-budget-table' not in args:
        args.extend(engine_options())
    return [str(SERVER),*args],x

class Engine:
    def __init__(self,buses,port,draft):
        self.buses=buses
        self.port=port
        self.draft=draft
        self.counter=Counter()
        self.lock=threading.RLock()
        self.stop=threading.Event()
        self.shutdown=threading.Event()
        self.status='off'
        self.note='等待启动'
        self.work=''
        self.history=[]
        self.config=dict(DEFAULT)
        self.data=ROOT/'.local'
        self.data.mkdir(exist_ok=True)
        self.path=self.data/'settings.json'
        if self.path.exists():
            try:self.config=validate(json.loads(self.path.read_bytes()))
            except (ValueError,TypeError):self.note='旧参数不可用，已加载默认值'
        self.meter=None
        self.gpus=[]
        self.issue='检测设备中'
        self.loaded=None
        self.worker=None
        self.fetcher=None
        self.downloading=False
        self.sensor=threading.Thread(target=self.watch,daemon=True)
        self.sensor.start()
    def watch(self):
        while not self.shutdown.is_set():
            try:
                self.cards,self.env=devices(self.buses)
                self.meter=Monitor(self.cards,self.env)
                self.issue=''
                while not self.shutdown.is_set():
                    self.gpus=self.meter.snap()
                    self.shutdown.wait(1)
            except Exception as exc:
                self.issue=str(exc)[:250]
                self.gpus=[]
            finally:
                if self.meter:self.meter.close()
                self.meter=None
            self.shutdown.wait(25)
    def state(self):
        with self.lock:
            return dict(status=self.status,note=self.note,issue=self.issue,work=self.work,
                config=self.config,loaded=self.loaded,boards=self.gpus,history=self.history[-60:],
                model=dl.inventory(self.draft),server=SERVER.is_file(),draft=self.draft,
                fetching=self.downloading,port=self.port,apiPort=getattr(self,'api_port',18090),platform='Windows' if WIN else 'Linux')
    def save(self,params):
        cfg=validate(params)
        with self.lock:
            tmp=self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(cfg,indent=2),'utf8')
            tmp.replace(self.path)
            self.config=cfg
    def download(self):
        with self.lock:
            if self.downloading or self.status!='off':raise RuntimeError("服务或下载任务正忙")
            self.downloading=True
            self.work='检查文件'
            def report(s):
                if self.shutdown.is_set():raise RuntimeError('下载已暂停')
                self.work=s
            def task():
                try:dl.acquire(self.draft,progress=report)
                except Exception as e:self.work=str(e)[:230]
                finally:self.downloading=False
            self.fetcher=threading.Thread(target=task,daemon=True)
            self.fetcher.start()
    def start(self):
        with self.lock:
            if self.downloading or self.status!='off':raise RuntimeError("服务或下载任务正忙")
            if not SERVER.is_file():raise RuntimeError("请先按 README 编译引擎")
            if self.issue or not self.meter:raise RuntimeError(self.issue or '等待硬件就绪')
            if dl.inventory(self.draft)['missing']:raise RuntimeError('模型不完整，请先下载')
            self.stop.clear()
            self.loaded=dict(self.config)
            self.status='starting'
            self.note='检查双卡与端口'
            self.worker=threading.Thread(target=self.launch,daemon=False)
            self.worker.start()
    def halt(self):
        with self.lock:
            if self.status!='off':
                self.note='正在释放双卡'
                self.status='stopping'
                self.stop.set()
    def launch(self):
        process=lease=None
        final='引擎已停止'
        log=self.data/('engine-'+str(time.time_ns())+'.log')
        try:
            lease=PairLock(self.cards)
            with socket.socket() as test:
                try:test.bind(('127.0.0.1',self.port))
                except OSError:raise RuntimeError('推理端口已被占用，不会接管其他服务')
            if WIN:
                for _ in range(40):
                    if self.stop.wait(.4):return
                    if len(self.gpus)==2 and all(g.get('temp') for g in self.gpus):break
                else:raise RuntimeError('两张卡温度读取不完整，请检查驱动与传感器')
            if any((g.get('temp') or 0)>=75 or (g.get('vram') or 0)>=86 for g in self.gpus):
                raise RuntimeError('当前卡温偏高，请待显卡降温后再试')
            if any((g.get('used') or 0)>2 for g in self.gpus):
                raise RuntimeError('显存占用较高，请先退出占用显卡的其他程序')
            cmd,env=command(self.env,self.loaded,self.draft,self.port)
            if self.stop.is_set():return
            self.note='正在加载模型与预热'
            started=time.monotonic()
            with log.open('xb') as f:
                process=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,
                                         creationflags=FLAGS,cwd=RUNTIME)
            if self.meter:self.meter.pid=process.pid
            hot=0
            while process.poll() is None:
                if self.stop.wait(.7):break
                if self.status=='starting':
                    with log.open('rb') as f:
                        f.seek(max(0,log.stat().st_size-65536))
                        tail=f.read().decode('utf8','replace')
                    if f' on http://127.0.0.1:{self.port}' in tail:
                        with self.lock:
                            if self.stop.is_set():break
                            self.status='ready'
                            self.history=[]
                            self.note=f'双卡已就绪 · 加载 {time.monotonic()-started:.1f} s'
                    elif time.monotonic()-started>480:raise RuntimeError('加载超时 · '+log.name)
                if WIN and (len(self.gpus)!=2 or any('temp' not in g for g in self.gpus)):
                    raise RuntimeError('显卡温度读数中断')
                temps=[(g.get('temp')or 0,g.get('vram')or 0) for g in self.gpus]
                hot=hot+1 if any(x>=80 or y>=90 for x,y in temps)else 0
                if hot>=3 or any(x>=85 or y>=94 for x,y in temps):raise RuntimeError('已触发温度保护')
            if not self.stop.is_set():raise RuntimeError(f'引擎退出，代码 {process.poll()} · .local/{log.name}')
        except Exception as exc:final=str(exc)[:245]
        finally:
            try:
                if process and process.poll() is None:
                    stop_process(process)
                    try:process.wait(timeout=65)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        final='本次服务超时，已结束子进程'
                if process and process.returncode==0:
                    tail=log.read_bytes()[-24000:]
                    if b'bad=0' not in tail or b'live 0 in 0 slabs at exit' not in tail:
                        final='已停止，请核对退出日志 · '+log.name
            finally:
                if self.meter:self.meter.pid=None
                if lease:lease.close()
                with self.lock:
                    self.loaded=None
                    self.note=final
                    self.status='off'
    def preview(self, value):
        n = self.counter.count(messages(value))
        with self.lock:
            ctx=(self.loaded or self.config)['ctx']
            return dict(prompt=n,ctx=ctx,limit=self.config['limit'])

    def prompt(self,value,delta,progress=None):
        turns=messages(value)
        with self.lock:
            if self.status!='ready':raise RuntimeError('请等待引擎就绪')
            config=dict(self.config)
            if config['limit']>=self.loaded['ctx']:raise ValueError('输出上限须小于已加载窗口')
            self.status='busy'
            self.note='正在生成'
        try:
            result=generate(self.port,turns,config,delta,progress)
            with self.lock:
                self.history.append(result)
                self.history=self.history[-60:]
            return result
        finally:
            with self.lock:
                if self.status=='busy':
                    self.status='ready'
                    self.note='双卡已就绪'
    def close(self):
        self.shutdown.set()
        self.halt()
        if self.worker:self.worker.join()
        self.sensor.join(timeout=10)
        if self.fetcher:self.fetcher.join(timeout=3)
        self.counter.close()
