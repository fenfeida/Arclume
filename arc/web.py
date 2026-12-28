"""Local only. Strict Host and Origin checks, no third-party resources or general file serving."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
import json
import secrets
from .download import ROOT

def create(engine,port):
    key=secrets.token_urlsafe(32)
    assets={'/':('index.html','text/html'),'/style.css':('style.css','text/css'),
            '/app.js':('app.js','application/javascript'),'/chat.js':('chat.js','application/javascript'),'/mark.svg':('mark.svg','image/svg+xml')}
    class Local(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def header(self,code,typ,size=None):
            self.send_response(code)
            self.send_header('Content-Type',typ+'; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            if size is not None:self.send_header('Content-Length',str(size))
            self.end_headers()
        def authorized(self):
            host=f'127.0.0.1:{self.server.server_port}'
            return self.headers.get('Host')==host and self.headers.get("Origin","http://"+host)=="http://"+host
        def answer(self,data,code=200):
            raw=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
            self.header(code,'application/json',len(raw))
            self.wfile.write(raw)
        def do_GET(self):
            if not self.authorized():return self.answer({},403)
            name=urlsplit(self.path).path
            if name=='/api/state':return self.answer(engine.state())
            if name not in assets:return self.answer({},404)
            f,typ=assets[name]
            raw=(ROOT/'web'/f).read_bytes()
            if f=='index.html':raw=raw.replace(b'__NONCE__',key.encode())
            self.header(200,typ,len(raw))
            self.wfile.write(raw)
        def do_POST(self):
            if not self.authorized() or self.headers.get('X-Arclume')!=key:
                return self.answer({},403)
            try:
                n=int(self.headers['Content-Length'])
                if not 0<n<=7800000 or self.headers.get_content_type()!='application/json':
                    return self.answer({},413)
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):raise ValueError('Invalid object')
                if self.path in ('/api/chat','/api/count'):
                    if ('messages' in data)==('prompt' in data):
                        raise ValueError('请选择一种消息格式')
                    value=data.get('messages',data.get('prompt'))
                    if self.path=='/api/count':
                        return self.answer(engine.preview(value))
                    self.header(200,'application/x-ndjson')
                    def send(**kw):
                        self.wfile.write((json.dumps(kw,ensure_ascii=False)+'\n').encode('utf8'))
                        self.wfile.flush()
                    try:
                        result=engine.prompt(value, lambda t:send(delta=t),
                                             lambda stats:send(progress=stats))
                        send(result=result)
                    except (ConnectionAbortedError,BrokenPipeError,ConnectionResetError):pass
                    except Exception as exc:send(error=str(exc)[:280])
                    return
                if self.path=='/api/start':engine.start()
                elif self.path=='/api/stop':engine.halt()
                elif self.path=='/api/save':engine.save(data)
                elif self.path=='/api/download':engine.download()
                else:return self.answer({},404)
                self.answer({'ok':True})
            except (ValueError,TypeError,RuntimeError,OSError) as exc:
                self.answer({'error':str(exc)[:280]},400)
    return ThreadingHTTPServer(('127.0.0.1',port),Local)
