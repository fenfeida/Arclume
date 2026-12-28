"""Run python connect.py in the extracted Arclume client directory. Python 3.11+, no packages."""
import getpass
import http.client
import ipaddress
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent


def request(url, context, key, path, data=None):
    if context:
        c = http.client.HTTPSConnection(url.hostname, url.port, context=context, timeout=150)
    else:
        c = http.client.HTTPConnection(url.hostname, url.port, timeout=150)
    try:
        headers = {'Authorization':'Bearer '+key, 'Content-Type':'application/json'}
        c.request('GET' if data is None else 'POST', '/v1/'+path,
                  None if data is None else json.dumps(data).encode(), headers)
        r = c.getresponse()
        if r.status == 401:
            raise RuntimeError('密钥不正确，请从弧光本机接入页重新复制。')
        if r.status == 503:
            raise RuntimeError('弧光引擎尚未就绪，请在主机上启动。')
        if r.status != 200:
            raise RuntimeError(f'HTTP {r.status} · 请检查模型、地址及接入页配置。')
        return json.loads(r.read(1024*1024))
    finally:
        c.close()


def main():
    cfg = json.loads((HERE/'connection.json').read_bytes())
    url = urlsplit(cfg['base_url'])
    addr = ipaddress.IPv4Address(url.hostname)
    if (url.scheme not in ('http','https') or (url.scheme == 'http' and not addr.is_loopback)
            or not addr.is_private or url.path != '/v1' or not url.port or url.username
            or url.password or url.query or url.fragment):
        raise ValueError('无效的弧光接入地址')
    cert = HERE/'arclume.pem'
    tls = ssl.create_default_context(cafile=str(cert)) if url.scheme == 'https' else None
    print('Arclume  · ',cfg['base_url'],' · ',cfg['model'])
    key = os.getenv('ARCLUME_API_KEY') or getpass.getpass('粘贴弧光专用 API Key（不会回显） > ').strip()
    if not key.startswith('arc-') or not key.isascii():
        raise ValueError('请使用接入页的弧光密钥，不要填写云端服务的密钥。')
    metadata = request(url,tls,key,'models/'+cfg['model'])
    if metadata.get('id') != cfg['model']:
        raise ValueError('返回的模型名不匹配')
    print('连接成功 ·',metadata['id'],'· 最大窗口',metadata.get('max_model_len','—'))
    if sys.argv[1:] == ['--chat']:
        answer = request(url,tls,key,'chat/completions',dict(
            model=cfg['model'],messages=[{'role':'user','content':'只回答 17 × 23 的结果。'}],
            temperature=0,max_tokens=32))
        print('试答 ·',answer['choices'][0]['message']['content'])
    elif sys.argv[1:2] == ['--'] and len(sys.argv)>2:
        env = os.environ.copy()
        env.update(OPENAI_BASE_URL=cfg['base_url'],OPENAI_API_KEY=key,OPENAI_MODEL=cfg['model'])
        for name in ('no_proxy','NO_PROXY'):
            env[name] = ','.join(filter(None,[env.get(name),url.hostname]))
        if tls:
            env.update(SSL_CERT_FILE=str(cert),REQUESTS_CA_BUNDLE=str(cert),NODE_EXTRA_CA_CERTS=str(cert))
        return subprocess.call(sys.argv[2:],env=env)
    elif sys.argv[1:]:
        raise ValueError('python connect.py [--chat | -- PROGRAM ARG ...]')
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except ssl.SSLCertVerificationError:
        sys.exit('证书与服务器不匹配或已过期。请向主机确认地址和证书指纹，再获取新的接入包。')
    except (OSError,ValueError,RuntimeError,KeyError,http.client.HTTPException) as e:
        sys.exit(str(e))
