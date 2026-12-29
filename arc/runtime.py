"""Optional panel state, chat and downloads on top of the native engine."""
import json
import threading
from . import download as dl
from .hardware import ROOT, SERVER, WIN
from .native import CONTEXTS, NativeEngine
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
    if values['ctx'] not in CONTEXTS or values['limit']>=values['ctx']:
        raise ValueError('请输入支持的上下文长度，输出上限须小于窗口容量')
    return dict(values)

class Engine(NativeEngine):
    def __init__(self, buses, port, draft):
        self.counter = Counter()
        self.history = []
        self.work = ''
        self.fetcher = None
        self.path = ROOT / '.local' / 'settings.json'
        config = dict(DEFAULT)
        invalid = False
        if self.path.exists():
            try:
                config = validate(json.loads(self.path.read_bytes()))
            except (ValueError, TypeError):
                invalid = True
        super().__init__(buses, port, draft, config=config, base=ROOT, options=engine_options())
        if invalid:
            self.note = '旧参数不可用，已加载默认值'

    def on_ready(self):
        self.history = []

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
        super().close()
        if self.fetcher:
            self.fetcher.join(timeout=3)
        self.counter.close()
