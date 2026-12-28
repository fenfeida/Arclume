"""Authenticated OpenAI-compatible inference proxy. Management is loopback-only."""
import contextlib
import io
import zipfile
import http.client
import ipaddress
import json
import secrets
import socket
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .access import Access, ROOT, interfaces, parse_interface
from .thinking import Thinking, harness_yaml

MODEL = 'qwen4-35b-a3b'
READ = {'/v1/models', '/v1/models/'+MODEL}
WRITE = {'/v1/chat/completions', '/v1/responses', '/v1/completions'}
LIMIT = 16 * 1024 * 1024
UI = {'/': ('access.html', 'text/html; charset=utf-8'),
      '/thinking': ('thinking.html', 'text/html; charset=utf-8'),
      '/thinking.js': ('thinking.js', 'application/javascript'),
      '/thinking.css': ('thinking.css', 'text/css'),
      '/access.js': ('access.js', 'application/javascript'),
      '/access.css': ('access.css', 'text/css'),
      '/style.css': ('style.css', 'text/css'),
      '/mark.svg': ('mark.svg', 'image/svg+xml')}


class Server(ThreadingHTTPServer):
    allow_reuse_address = not hasattr(socket, 'SO_EXCLUSIVEADDRUSE')
    request_queue_size = 16

    def __init__(self, gateway, bind, network=None, tls=None):
        self.gateway, self.network, self.tls = gateway, network, tls
        self.slots = threading.BoundedSemaphore(16)
        super().__init__(bind, Handler)

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def verify_request(self, request, address):
        return (ipaddress.IPv4Address(address[0]) in self.network
                if self.network else address[0] == '127.0.0.1')

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            request.settimeout(8)
            if self.tls:
                request = self.tls.wrap_socket(request, server_side=True)
            request.settimeout(30)
            self.finish_request(request, address)
        except (OSError, ValueError, http.client.HTTPException):
            pass
        finally:
            self.shutdown_request(request)
            self.slots.release()

    def serve(self):
        self.worker = threading.Thread(target=self.serve_forever, args=(.15,), daemon=True)
        self.worker.start()

    def close(self):
        self.shutdown()
        self.server_close()
        self.worker.join(timeout=2)


class Gateway:
    def __init__(self, port=18090, upstream=18089, ready=None, folder=None):
        self.upstream = upstream
        self.ready = ready or (lambda: True)
        self.nonce = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.local = Server(self, ('127.0.0.1', port))
        self.port = self.local.server_port
        self.host = f'127.0.0.1:{self.port}'
        self.lan = self.cert = None
        self.fingerprint = self.warning = self.interface = ''
        self.addresses = []
        try:
            self.access = Access(folder)
            self.thinking = Thinking(self.access.folder)
        except Exception:
            self.local.server_close()
            raise

    def start(self, lan=None):
        try:
            value = self.access.selection() if lan is None else lan
            if value or lan is not None:
                self.configure(value)
        except (OSError, ValueError, RuntimeError) as exc:
            if lan is not None:
                self.local.server_close()
                raise
            self.warning = '局域网入口未启动，请检查网卡和证书。'+str(exc)[:140]
        self.local.serve()
        threading.Thread(target=self.refresh_addresses, daemon=True).start()
        return self

    def refresh_addresses(self):
        self.addresses = interfaces()

    def configure(self, value):
        with self.lock:
            if not isinstance(value, str):
                raise ValueError('请选择本机内网地址')
            if not value:
                self.access.save('')
                if self.lan:
                    self.lan.close()
                self.lan = self.cert = None
                self.interface = self.fingerprint = self.warning = ''
                return
            iface = parse_interface(value)
            if self.lan:
                if self.interface == str(iface):
                    return
                raise ValueError('请先关闭现有局域网入口')
            context, cert, fp = self.access.tls(iface.ip)
            server = Server(self, (str(iface.ip), self.port), iface.network, context)
            try:
                self.access.save(str(iface))
            except Exception:
                server.server_close()
                raise
            self.lan, self.cert = server, cert
            self.interface, self.fingerprint, self.warning = str(iface), fp, ''
            server.serve()

    def describe(self):
        with self.lock:
            return dict(local='http://'+self.host+'/v1', model=MODEL, online=bool(self.ready()),
                        lan=f'https://{self.lan.server_address[0]}:{self.port}/v1' if self.lan else '',
                        allow=str(self.lan.network) if self.lan else '',
                        interface=self.interface, addresses=self.addresses,
                        fingerprint=self.fingerprint, warning=self.warning, suffix=self.access.key[-4:])

    def client_zip(self, lan):
        with self.lock:
            if lan and not self.lan:
                raise ValueError('尚未开启局域网共享')
            base = ('https://'+self.lan.server_address[0]+':'+str(self.port)
                    if lan else 'http://'+self.host)+'/v1'
            out = io.BytesIO()
            with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr('connection.json', json.dumps(dict(base_url=base, model=MODEL), indent=2))
                z.writestr('deepseek-harness.yml', harness_yaml(base))
                for name in ('connect.py','README.md'):
                    z.write(ROOT/'examples'/'harness'/name, name)
                if lan:
                    z.write(self.cert,'arclume.pem')
            return out.getvalue()

    def check(self, lan):
        with self.lock:
            if lan:
                if not self.lan:
                    raise ValueError('尚未开启局域网共享')
                tls = ssl.create_default_context(cafile=str(self.cert))
                conn = http.client.HTTPSConnection(self.lan.server_address[0], self.port, context=tls, timeout=8)
            else:
                conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=8)
        try:
            conn.request('GET','/v1/models',headers={'Authorization':'Bearer '+self.access.key})
            r = conn.getresponse()
            if r.status != 200:
                raise RuntimeError(f'HTTP {r.status} · 请确认引擎已就绪')
            model = json.loads(r.read())['data'][0]
            return dict(tls=lan, model=model['id'], context=model['max_model_len'])
        finally:
            conn.close()

    def close(self):
        self.local.close()
        with self.lock:
            if self.lan:
                self.lan.close()
                self.lan = None


def body_for_proxy(obj, path, thinking=None):
    if not isinstance(obj, dict):
        raise ValueError('Expected a JSON object')
    if obj.setdefault('model', MODEL) != MODEL:
        raise ValueError(f'Use model {MODEL}')
    if thinking is not None and path == '/v1/chat/completions':
        thinking.apply(obj)
    # Agent clients expect the answer in content. Keep explicit requests for reasoning.
    if path != '/v1/completions':
        flags = obj.get('chat_template_kwargs') or {}
        reasoning = obj.get('reasoning') or {}
        if (isinstance(flags, dict) and isinstance(reasoning, dict)
                and 'enable_thinking' not in flags and 'enable_thinking' not in obj
                and not flags.get('reasoning_effort')
                and not obj.get('reasoning_effort') and not reasoning.get('effort')):
            obj['enable_thinking'] = False
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'
    server_version = 'Arclume'
    sys_version = ''

    def log_message(self, *args):
        pass

    def header(self, code, mime, length=None, download=None):
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Connection', 'close')
        self.send_header('Content-Security-Policy', "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        if download:
            self.send_header('Content-Disposition',f'attachment; filename="{download}"')
        if code == 401:
            self.send_header('WWW-Authenticate', 'Bearer')
        if length is not None:
            self.send_header('Content-Length', str(length))
        self.end_headers()

    def reply(self, data, code=200):
        raw = json.dumps(data, ensure_ascii=False).encode()
        self.header(code, 'application/json; charset=utf-8', len(raw))
        self.wfile.write(raw)

    def problem(self, status, text, kind='invalid_request_error'):
        self.reply({'error':{'message':text, 'type':kind, 'param':None, 'code':status}}, status)

    def read_json(self):
        if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length', [])) != 1:
            raise ValueError('One Content-Length header is required')
        n = int(self.headers['Content-Length'])
        if not 0 < n <= LIMIT or self.headers.get_content_type() != 'application/json':
            raise ValueError('Expected JSON of at most 16 MiB')
        raw = self.rfile.read(n)
        if len(raw) != n:
            raise ValueError('Incomplete JSON body')
        return json.loads(raw.decode('utf-8'))

    def do_GET(self):
        self.route(False)

    def do_POST(self):
        self.route(True)

    def route(self, post):
        self.close_connection = True
        gateway = self.server.gateway
        lan = self.server.network is not None
        if lan and self.server is not gateway.lan:
            return self.problem(403,'LAN service is disabled')
        if not lan and self.headers.get('Host') not in (gateway.host, 'localhost:'+str(gateway.port)):
            return self.problem(403,'Invalid host')
        path = self.path.rstrip('/') or '/'
        if path in (WRITE if post else READ):
            auth = self.headers.get_all('Authorization', [])
            if len(auth) != 1 or not secrets.compare_digest(auth[0].encode(), ('Bearer '+gateway.access.key).encode()):
                return self.problem(401,'A valid Arclume API key is required','authentication_error')
            if not gateway.ready():
                return self.problem(503, 'Arclume engine is not ready', 'server_error')
            try:
                payload = body_for_proxy(self.read_json(), path, gateway.thinking) if post else None
            except (ValueError, RecursionError) as exc:
                return self.problem(400, str(exc)[:180])
            return self.forward(path, payload)
        if lan:
            return self.problem(404, 'Unknown endpoint')
        if self.headers.get('Origin') not in (None, 'http://'+self.headers['Host']):
            return self.problem(403, 'Invalid origin')
        if not post and path in UI:
            file, mime = UI[path]
            data = (ROOT/'web'/file).read_bytes()
            if file in ('access.html', 'thinking.html'):
                data = data.replace(b'__NONCE__', gateway.nonce.encode())
            self.header(200, mime, len(data))
            self.wfile.write(data)
            return
        if not post and path in ('/deepseek-local.yml', '/deepseek-lan.yml'):
            url = gateway.describe()['lan' if path == '/deepseek-lan.yml' else 'local']
            if not url:
                return self.problem(400, '尚未开启局域网共享')
            data = harness_yaml(url).encode()
            self.header(200, 'application/yaml', len(data), download='deepseek-harness.yml')
            self.wfile.write(data)
            return
        if not post and path in ('/client-local.zip','/client-lan.zip'):
            try:
                data = gateway.client_zip(path == '/client-lan.zip')
            except ValueError as exc:
                return self.problem(400,str(exc))
            self.header(200, 'application/zip',len(data),download='Arclume-Client.zip')
            self.wfile.write(data)
            return
        if not post and path == '/arclume.pem' and gateway.cert:
            data = gateway.cert.read_bytes()
            self.header(200, 'application/x-pem-file', len(data), download='arclume.pem')
            self.wfile.write(data)
            return
        if not post or path not in ('/access/info','/access/key','/access/rotate','/access/lan','/access/check','/access/thinking'):
            return self.problem(404,'Unknown endpoint')
        if self.headers.get('X-Arclume') != gateway.nonce:
            return self.problem(403,'请刷新接入页')
        try:
            data = self.read_json()
            if not isinstance(data, dict):
                return self.problem(400, 'Expected an object')
            if path == '/access/thinking':
                if data:
                    if data.keys() != {'config', 'revision'}:
                        return self.problem(400, '预设保存格式无效')
                    gateway.thinking.save(data['config'], data['revision'])
                return self.reply(gateway.thinking.info())
            if path == '/access/check':
                return self.reply(gateway.check(data.get('lan') is True))
            if path == '/access/key':
                return self.reply({'key':gateway.access.key})
            if path == '/access/rotate':
                gateway.access.rotate()
            if path == '/access/lan':
                gateway.configure(data.get('interface'))
            return self.reply(gateway.describe())
        except (OSError, ValueError, RuntimeError, RecursionError) as exc:
            return self.problem(400, str(exc)[:200])

    def forward(self, path, body):
        # Rebuild the request with a fixed loopback destination and no client credentials.
        conn = http.client.HTTPConnection('127.0.0.1', self.server.gateway.upstream, timeout=600)
        sent = False
        try:
            conn.request('POST' if body else 'GET', path, body, {'Content-Type':'application/json'})
            res = conn.getresponse()
            if path in READ and res.status == 200:
                raw = json.loads(res.read(1024 * 1024))
                models = raw['data'] if path == '/v1/models' else [raw]
                # Do not publish hardware inventory or operating parameters to other hosts.
                keep = ('id','object','created','owned_by','max_model_len')
                clean = [{k:m[k] for k in keep if k in m} for m in models if m.get('id') == MODEL]
                if not clean:
                    return self.problem(503, 'The expected Arclume model is not loaded', 'server_error')
                return self.reply({'object':'list','data':clean} if path == '/v1/models' else clean[0])
            mime = res.getheader('Content-Type','application/json').split(';')[0]
            if mime not in ('application/json','text/event-stream'):
                return self.problem(502, 'Unexpected upstream content type', 'server_error')
            sent = True
            self.header(res.status, mime+'; charset=utf-8', res.length)
            while data := res.read1(16384):
                self.wfile.write(data)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            if not sent:
                self.problem(502,'Upstream connection closed','server_error')
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            if not sent:
                self.problem(503,'Start the Arclume inference engine first','server_error')
        finally:
            conn.close()


def check_model(port):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
    try:
        conn.request('GET','/v1/models')
        r = conn.getresponse()
        return r.status == 200 and any(
            m.get('id') == MODEL and m.get('owned_by') == 'xenithium'
            for m in json.loads(r.read(1024*1024)).get('data', []))
    except (ValueError, TypeError, AttributeError, OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def web_active(port, upstream):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
    try:
        c.request('GET', '/api/state')
        r = c.getresponse()
        return r.status == 200 and json.loads(r.read(1024*1024)).get('port') == upstream
    except (ValueError, AttributeError, OSError, http.client.HTTPException):
        return False
    finally:
        c.close()


@contextlib.contextmanager
def running(port, upstream, ready, lan=None):
    server = Gateway(port, upstream, ready).start(lan)
    try:
        print('Arclume API   http://'+server.host+'/', flush=True)
        if server.lan:
            print('LAN HTTPS     https://'+server.lan.server_address[0]+':'+str(server.port)+'/v1',flush=True)
        if server.warning:
            print(server.warning,flush=True)
        yield server
    finally:
        server.close()
