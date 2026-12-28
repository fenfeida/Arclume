"""Local secrets and TLS configuration for one explicitly selected private IPv4 interface."""
from pathlib import Path
import hashlib
import ipaddress
import json
import os
import secrets
import shutil
import ssl
import subprocess
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = tuple(ipaddress.ip_network(s) for s in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16'))
FLAGS = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0


def parse_interface(value):
    try:
        ip = ipaddress.IPv4Interface(value)
    except (ValueError, TypeError):
        raise ValueError('请填写本机内网 IPv4 和子网前缀，如 192.168.1.20/24') from None
    if not 16 <= ip.network.prefixlen <= 30 or not any(ip.network.subnet_of(n) for n in PRIVATE):
        raise ValueError('仅接受私有 IPv4 地址，前缀范围 /16 至 /30。可指定更小的可信子网')
    if ip.ip in (ip.network.network_address, ip.network.broadcast_address):
        raise ValueError('请使用主机地址')
    return ip


def _run(command):
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, check=True,
                          timeout=35, creationflags=FLAGS)


def interfaces():
    """Suggest addresses. Binding to the chosen address provides a second check."""
    try:
        if os.name == 'nt':
            args = ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                    "Get-NetIPAddress -AddressFamily IPv4 -AddressState Preferred | "
                    "ForEach-Object { $_.IPAddress + '/' + $_.PrefixLength }"]
            values = _run(args).stdout.decode('ascii', 'ignore').split()
        else:
            devices = json.loads(_run(['ip', '-j', '-4', 'addr', 'show', 'up']).stdout)
            values = [f"{i['local']}/{i['prefixlen']}" for d in devices for i in d.get('addr_info', [])]
    except (OSError, ValueError, subprocess.SubprocessError, KeyError):
        return []
    result = []
    for value in values:
        try:
            result.append(str(parse_interface(value)))
        except ValueError:
            pass
    return sorted(set(result))


def write_private(path, data):
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='ascii', newline='\n') as f:
            f.write(data)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


class Access:
    def __init__(self, folder=None):
        self.folder = Path(folder) if folder else ROOT/'.local'/'api'
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.key_path = self.folder/'api.key'
        self.profile = self.folder/'network.json'
        self.lock = threading.Lock()
        if not self.key_path.exists():
            self.rotate()
        self.key = self.key_path.read_text('ascii').strip()
        if len(self.key) < 40 or not self.key.startswith('arc-'):
            raise RuntimeError('Invalid Arclume API key file')

    def rotate(self):
        with self.lock:
            key = 'arc-' + secrets.token_urlsafe(32)
            write_private(self.key_path, key + '\n')
            self.key = key

    def selection(self):
        if self.profile.is_file():
            return json.loads(self.profile.read_bytes()).get('lan', '')
        return ''

    def save(self, value):
        write_private(self.profile, json.dumps({'lan': value}, indent=2) + '\n')

    def tls(self, address):
        address = str(ipaddress.IPv4Address(address))
        root = self.folder/address
        cert, key = root/'arclume.pem', root/'server.key'
        if not root.exists():
            with tempfile.TemporaryDirectory(dir=self.folder) as temp:
                stage = Path(temp)/'pair'
                stage.mkdir(mode=0o700)
                crt, pem = stage/cert.name, stage/key.name
                pwsh = shutil.which('pwsh.exe') if os.name == 'nt' else None
                openssl = shutil.which('openssl')
                if openssl:
                    command = [openssl, 'req','-x509','-newkey','rsa:3072','-sha256',
                               '-nodes','-days','365','-subj','/CN=Arclume '+address,
                               '-addext','subjectAltName=IP:'+address,
                               '-addext','basicConstraints=critical,CA:FALSE',
                               '-addext','keyUsage=critical,digitalSignature',
                               '-addext','extendedKeyUsage=serverAuth',
                               '-out',str(crt),'-keyout',str(pem)]
                elif pwsh:
                    command = [pwsh, '-NoProfile','-NonInteractive','-File',
                               str(ROOT/'windows/tools/lan-cert.ps1'), '-Address', address,
                               '-CertFile',str(crt),'-KeyFile',str(pem)]
                else:
                    raise RuntimeError('首次开启 HTTPS 请安装 OpenSSL 3 或 Windows PowerShell 7.4+ (pwsh)')
                try:
                    _run(command)
                except subprocess.SubprocessError as exc:
                    raise RuntimeError('创建证书失败，请检查 OpenSSL 或 PowerShell 7.4+ 环境') from exc
                pem.chmod(0o600)
                stage.rename(root)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(cert, key)
        der = ssl.PEM_cert_to_DER_cert(cert.read_text('ascii'))
        return ctx, cert, hashlib.sha256(der).hexdigest().upper()
