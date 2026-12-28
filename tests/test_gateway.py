"""Offline network tests use ephemeral ports, a fake engine and disposable credentials."""
import hashlib
import http.client
import io
import ipaddress
import json
import os
import shutil
import ssl
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from arc.access import Access, parse_interface
from arc.gateway import Gateway, MODEL, Server, body_for_proxy, check_model


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, mime='application/json'):
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        model = dict(id=MODEL, object='model', owned_by='xenithium',
                     max_model_len=262144, devices=['private'])
        data = {'object': 'list', 'data': [model]} if self.path == '/v1/models' else model
        self.send(json.dumps(data).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if body.get('stream'):
            self.send(b'data: {"id":"sample"}\n\ndata: [DONE]\n\n', 'text/event-stream')
            return
        self.send(json.dumps(dict(auth=self.headers.get('Authorization'),
                                  path=self.path, body=body)).encode())


class GatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = ThreadingHTTPServer(('127.0.0.1', 0), Stub)
        cls.worker = threading.Thread(target=cls.up.serve_forever, args=(.05,), daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.up.shutdown()
        cls.up.server_close()
        cls.worker.join(timeout=2)

    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch('arc.gateway.interfaces', return_value=[]))
        self.g = Gateway(0, self.up.server_port, folder=folder).start()
        self.addCleanup(self.g.close)
        self.auth = {'Authorization': 'Bearer ' + self.g.access.key}
        self.admin = {'X-Arclume': self.g.nonce}

    def request(self, path, headers=None, obj=None, tls=None):
        if tls:
            c = http.client.HTTPSConnection('127.0.0.1', self.g.lan.server_port,
                                           context=tls, timeout=4)
        else:
            c = http.client.HTTPConnection('127.0.0.1', self.g.port, timeout=4)
        try:
            h = {'Content-Type': 'application/json', **(headers or {})}
            c.request('GET' if obj is None else 'POST', path,
                      None if obj is None else json.dumps(obj), h)
            r = c.getresponse()
            return r.status, r.getheader('Content-Type'), r.read()
        finally:
            c.close()

    def test_models_and_readiness(self):
        self.assertTrue(check_model(self.up.server_port))
        for headers in ({}, {'Authorization': 'Bearer invalid'}):
            status, _, raw = self.request('/v1/models', headers)
            self.assertEqual(status, 401)
            self.assertEqual(json.loads(raw)['error']['type'], 'authentication_error')
        self.assertEqual(self.g.check(False)['context'], 262144)
        for path in ('/v1/models', '/v1/models/' + MODEL):
            status, _, raw = self.request(path, self.auth)
            self.assertEqual(status, 200)
            self.assertIn(MODEL.encode(), raw)
            self.assertNotIn(b'devices', raw)
        self.g.ready = lambda: False
        self.assertEqual(self.request('/v1/models', self.auth)[0], 503)

    def test_proxy_preserves_tools_but_strips_key(self):
        data = {'messages': [{'role': 'user', 'content': '天气'}],
                'tools': [{'type': 'function', 'function': {'name': 'weather'}}]}
        status, _, raw = self.request('/v1/chat/completions', self.auth, data)
        self.assertEqual(status, 200)
        result = json.loads(raw)
        self.assertIsNone(result['auth'])
        self.assertEqual(result['body'], dict(data, model=MODEL, enable_thinking=False))
        explicit = {'reasoning': {'effort': 'low'}, 'input': 'hello', 'model': MODEL}
        self.assertEqual(json.loads(body_for_proxy(explicit.copy(), '/v1/responses')), explicit)
        status, _, raw = self.request('/v1/completions', self.auth, {'prompt': 'test'})
        self.assertEqual(status, 200)
        self.assertNotIn('enable_thinking', json.loads(raw)['body'])

    def test_stream_and_validation(self):
        for path in ('/v1/chat/completions', '/v1/responses'):
            code, mime, raw = self.request(path, self.auth, {'stream': True})
            self.assertEqual(code, 200)
            self.assertIn('text/event-stream', mime)
            self.assertEqual(raw, b'data: {"id":"sample"}\n\ndata: [DONE]\n\n')
            for bad in ([], {'model': 'unknown'}):
                self.assertEqual(self.request(path, self.auth, bad)[0], 400)
        for path in ('/api/stop', '/v1/../api/stop', '/v1/chat/completions?target=x'):
            self.assertEqual(self.request(path, self.auth, {})[0], 404)

    def test_admin_boundary_and_rotation(self):
        self.assertEqual(self.request('/', {'Host': 'untrusted.invalid'})[0], 403)
        html = self.request('/')[2]
        self.assertIn(self.g.nonce.encode(), html)
        self.assertNotIn(self.g.access.key.encode(), html)
        for headers in ({}, dict(self.admin, Origin='https://untrusted.invalid')):
            self.assertEqual(self.request('/access/key', headers, {})[0], 403)
        self.assertEqual(self.request('/access/rotate', self.admin, {})[0], 200)
        self.assertEqual(self.request('/v1/models', self.auth)[0], 401)
        self.assertEqual(self.g.check(False)['model'], MODEL)
        self.assertTrue(Access(self.g.access.folder).key == self.g.access.key)

    def test_client_zip(self):
        self.assertEqual(self.request('/client-lan.zip')[0], 400)
        code, _, raw = self.request('/client-local.zip')
        self.assertEqual(code, 200)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            self.assertEqual(set(z.namelist()), {'deepseek-harness.yml', 'README.md', 'connect.py', 'connection.json'})
            self.assertEqual(json.loads(z.read('connection.json')),
                             {'model': MODEL, 'base_url': 'http://' + self.g.host + '/v1'})
            self.assertTrue(all(self.g.access.key.encode() not in z.read(n) for n in z.namelist()))

    def test_control_plane(self):
        self.assertEqual(self.request('/thinking')[0], 200)
        self.assertEqual(self.request('/access/thinking', self.auth, {})[0], 403)
        info = json.loads(self.request('/access/thinking', self.admin, {})[2])
        cfg = info['config']
        cfg['profiles']['balanced']['low'] = 681
        change = dict(config=cfg, revision=info['revision'])
        self.assertEqual(self.request('/access/thinking', self.admin, change)[0], 200)
        self.assertEqual(self.request('/access/thinking', self.admin, change)[0], 400)
        reply = self.request('/v1/chat/completions', self.auth, {'reasoning_effort':'low'})
        self.assertEqual(json.loads(reply[2])['body']['thinking_token_budget'], 681)
        self.assertEqual(self.request('/deepseek-local.yml')[0], 200)
        self.assertEqual(self.request('/deepseek-lan.yml')[0], 400)

    def test_subnet(self):
        for bad in ('127.0.0.1/24', '0.0.0.0/0', '198.18.0.1/24', '8.8.8.8/24', '10.0.0.0/24',
                    '10.0.0.255/24', '192.168.1.10/32', '10.0.0.1/8', '::1', 'bad'):
            with self.assertRaises(ValueError):
                parse_interface(bad)
        net = parse_interface('192.168.1.20/24').network
        with Server(self.g, ('127.0.0.1', 0), network=net) as server:
            self.assertTrue(server.verify_request(None, ('192.168.1.9', 1)))
            self.assertFalse(server.verify_request(None, ('192.168.2.9', 1)))

    @unittest.skipUnless(shutil.which('openssl') or (os.name == 'nt' and shutil.which('pwsh.exe')),
                         'TLS fixture requires OpenSSL or PowerShell 7')
    def test_tls_listener_exposes_only_inference(self):
        # Exercise the real TLS path over loopback without binding an external address.
        ctx, cert, digest = self.g.access.tls('127.0.0.1')
        der = ssl.PEM_cert_to_DER_cert(cert.read_text('ascii'))
        self.assertEqual(digest, hashlib.sha256(der).hexdigest().upper())
        self.g.cert = cert
        self.g.lan = Server(self.g, ('127.0.0.1', 0), ipaddress.ip_network('127.0.0.0/8'), ctx)
        self.g.lan.serve()
        client = ssl.create_default_context(cafile=str(cert))
        self.assertEqual(self.request('/v1/models', tls=client)[0], 401)
        self.assertEqual(self.request('/v1/models', self.auth, tls=client)[0], 200)
        for path in ('/', '/arclume.pem', '/client-lan.zip', '/access.js', '/thinking', '/deepseek-lan.yml'):
            self.assertEqual(self.request(path, self.auth, tls=client)[0], 404)
        for path in ('/access/key', '/access/rotate', '/access/thinking', '/api/stop'):
            self.assertEqual(self.request(path, self.admin, {}, client)[0], 404)
        with zipfile.ZipFile(io.BytesIO(self.g.client_zip(True))) as z:
            self.assertEqual(set(z.namelist()), {'deepseek-harness.yml', 'arclume.pem', 'connection.json', 'connect.py', 'README.md'})
            self.assertEqual(z.read('arclume.pem'), cert.read_bytes())
            self.assertTrue(all(self.g.access.key.encode() not in z.read(n) for n in z.namelist()))
        self.g.configure('')
        self.assertIsNone(self.g.lan)
        self.assertEqual(Access(self.g.access.folder).selection(), '')
