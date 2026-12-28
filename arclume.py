"""Arclume command line. Python 3.11+, standard library only."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from arc import download as dl
from arc.hardware import WIN, ROOT, PLATFORM, SERVER, environment, probe, choose, devices
from arc.runtime import Engine, validate, DEFAULT
from arc.web import create
from arc.gateway import running, check_model, web_active

def buses(s):
    ids=tuple(map(int,s.split(',')))
    if len(set(ids))!=2 or len(ids)!=2 or min(ids)<0 or max(ids)>255:
        raise argparse.ArgumentTypeError("Specify two distinct decimal PCI buses, e.g. 3,7")
    return ids

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['setup','build','doctor','models','web','serve','api'],default='web',nargs='?')
    p.add_argument('--gpus',type=buses,default=os.getenv('ARCLUME_GPUS'))
    p.add_argument('--models-dir',type=Path)
    p.add_argument('--draft',choices=['mix','dblaze','both'],default='mix' if WIN else 'dblaze')
    p.add_argument('--ctx',type=int,choices=[4096,8192,16384,32768,65536,131072,262144])
    p.add_argument('--port',type=int,default=18089,help='Inference API port')
    p.add_argument('--web-port',type=int,default=17842)
    p.add_argument('--api-port',type=int,default=18090,help='Authenticated gateway port')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--lan',metavar='IP/PREFIX',help='Opt into HTTPS on this local subnet, e.g. 192.168.1.20/24')
    group.add_argument('--no-lan',action='store_true',help='Turn off saved LAN access')
    p.add_argument('--watch-web',action='store_true',help='End standalone API service when the associated panel exits')
    p.add_argument('--verify',action='store_true',help='Hash existing model files without downloading')
    p.add_argument('--metadata-only',action='store_true',help='Skip safetensors')
    p.add_argument('--open',action='store_true',help='Open web panel in browser')
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    ports=(a.port,a.web_port,a.api_port)
    if not 1<=a.jobs<=16 or len(set(ports))!=3 or not all(1024<=v<65536 for v in ports):
        p.error("Use different ports in 1024..65535, jobs 1..16")
    if a.models_dir:dl.MODELS=a.models_dir.expanduser().resolve()
    draft={'mix':'bl-mix','dblaze':'bl-dblaze','both':'both'}[a.draft]
    if draft=='both' and a.action!='models':p.error('--draft both is for models only')
    if a.action=='models':
        dl.acquire(draft,a.verify,a.metadata_only)
        return 0
    if a.action=='setup':
        if WIN:
            dl.setup_windows()
            return 0
        print("Use the Linux prerequisites from linux/README.md, then python3 arclume.py build")
        return 0
    if a.action=='build':
        env=dict(os.environ,ARCLUME_JOBS=str(a.jobs),ARCLUME_PYTHON=sys.executable)
        if WIN:
            from windows.tools import driver
            selected=driver.stage()
            env['ARCLUME_DRIVER_IGC']='1' if selected else '0'
            print("AOT backend:", "installed driver" if selected else "oneAPI toolkit",flush=True)
        return subprocess.call(['cmd.exe','/d','/c','build.cmd']if WIN else ['bash','build.sh'],cwd=PLATFORM,env=env)
    if a.action=='doctor':
        inv=dl.inventory(draft)
        print("System:",sys.platform,"Python:",sys.version.split()[0])
        print("Model directory:",dl.MODELS)
        print("Weights:",round(inv["installed"]/2**30,2),"/",round(inv["total"]/2**30,2),"GiB")
        print("Engine:",SERVER,"OK" if SERVER.is_file() else "not built")
        print("16GB Arc A770 buses:",[x['bus']for x in probe(environment())])
        pair,_=devices(a.gpus)
        print("Selected:",[x['bus'] for x in pair])
        return 0 if SERVER.is_file() and not inv["missing"] else 1
    def interrupt(*args):raise KeyboardInterrupt
    if hasattr(signal,'SIGTERM'):signal.signal(signal.SIGTERM,interrupt)
    lan='' if a.no_lan else a.lan
    if a.action=='api':
        if a.watch_web and not web_active(a.web_port,a.port):
            raise RuntimeError('Start the Arclume panel first')
        with running(a.api_port,a.port,lambda:check_model(a.port),lan) as serving:
            if a.open:
                import webbrowser
                webbrowser.open('http://'+serving.host+'/')
            failures=0
            while failures<3:
                time.sleep(2)
                if a.watch_web:
                    failures=0 if web_active(a.web_port,a.port) else failures+1
        return 0
    engine=Engine(a.gpus,a.port,draft)
    engine.api_port=a.api_port
    try:
        if a.ctx:engine.config=validate(dict(engine.config,ctx=a.ctx))
        with running(a.api_port,a.port,lambda:engine.status in ('ready','busy'),lan):
            if a.action=='serve':
                while engine.issue=='检测设备中':time.sleep(.2)
                engine.start()
                ready=False
                while engine.status!='off':
                    if engine.status=='ready' and not ready:
                        print(f"READY http://127.0.0.1:{a.port}/v1",flush=True)
                        ready=True
                    time.sleep(.6)
                raise RuntimeError(engine.note)
            with create(engine,a.web_port) as web:
                url=f'http://127.0.0.1:{web.server_port}/'
                print("Arclume · "+url+"   Ctrl+C to exit",flush=True)
                if a.open:
                    import webbrowser
                    webbrowser.open(url)
                web.serve_forever()
    finally:engine.close()

if __name__=='__main__':
    try:sys.exit(main())
    except KeyboardInterrupt:pass
    except Exception as exc:
        print(str(exc),file=sys.stderr)
        sys.exit(1)
