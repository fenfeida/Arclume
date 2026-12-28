"""Build SYCL images in units. Cache device bundles independently to make host optimizations testable in seconds."""
from pathlib import Path
from functools import cache
import re,json,hashlib,sys,time,subprocess as sp,os,shutil,struct
from concurrent.futures import ThreadPoolExecutor
from argparse import ArgumentParser
root=Path(__file__).resolve().parent.parent;os.chdir(root)
for folder in ['build','logs','runtime']:Path(folder).mkdir(exist_ok=True)
p=ArgumentParser()
p.add_argument('action',choices=['image','link','all','status'],default='all',nargs='?')
p.add_argument('--only',default='')
p.add_argument('--target',default='spir64_gen',choices=['spir64_gen','spir64'])
p.add_argument('--binary',default='s842a')
p.add_argument('--local-igc',default='(?!)',help='use locally installed Intel backend for the matching kernels')
p.add_argument('--jit',default='',help='regex for diagnostics using SPIR-V on selected units, link only')
p.add_argument('--variant',default='base')
p.add_argument('--variant-only',default='',help='Use the named variant only for matching units. The rest must be cached base images.')
p.add_argument('--also-alternate',default='',help='Additional compatible alternate set. Names must not overlap.')
p.add_argument('--alternate',default='',help='Link checked Windows SYCL wrappers for an experimental DG2 build.')
p.add_argument('--overlay-only',default='.',help='Restrict alternate device wrappers to a matching subset of units.')

p.add_argument('--grf',default='',help='Extra 256 GRF filenames, regex')
p.add_argument('--split',default='per_kernel',choices=['per_kernel','per_source','auto'])
p.add_argument('--part',action='store_true')
p.add_argument('--force',action='store_true')
p.add_argument('-j',type=int,default=2)
p.add_argument('--jobs',type=int,default=2)
p.add_argument('--wait',type=int,default=0,help='wait for ongoing TU builds')
a=p.parse_args()
if not re.fullmatch('[a-zA-Z0-9_-]{1,50}',a.variant) or not re.fullmatch('[a-zA-Z0-9_-]{1,50}',a.binary):p.error('unsafe binary or variant name')
if a.variant_only and (a.variant=='base' or a.jit or a.split!='per_kernel'):p.error('--variant-only requires a separate AOT variant using the default split')
if a.also_alternate and not a.alternate:p.error('specify the primary --alternate first')
icx=shutil.which('icx.exe')
if not icx or not os.environ.get('VCToolsInstallDir'):sys.exit('call env.cmd first')
d=root/'build'/('obj-'+a.target)
out=root/'build'/('bundle-'+a.target+'-'+a.variant)
logs=root/'logs'/('bundle-'+a.target+'-'+a.variant)
for sub in [out,logs]:sub.mkdir(exist_ok=True)
# Partial builds and full links share the same AOT image directory.
if a.action!='status':
    import msvcrt
    gate=(out/'bundle.lock').open('a+b')
    while True:
        try:
            gate.seek(0)
            msvcrt.locking(gate.fileno(),msvcrt.LK_NBLCK,1)
            break
        except OSError as exc:
            if exc.errno!=13:raise
            time.sleep(1)
tasks=json.loads(Path('targets.json').read_text('utf8'))
tasks+=[dict(name='win_'+f.stem,kind='win',path=str(f)) for f in sorted(Path('app').glob('*.cpp')) if f.name not in ['devices.cpp','probe.cpp']]
xl=set('w4a16_rows onednn_pf gqa_rows gqa_staged gqa_fa gqa_seg gqa_sdpa qsa_pf qsa_pf2_xl gdn_core16 moe_rows_gu moe_aff_rows vit_onednn'.split())
def jit(t):return bool(a.jit and a.action=='link' and re.search(a.jit,t['name']))
def arch(t):return 'spir64' if jit(t) else a.target
def obj(t):return (root/'build'/('obj-'+arch(t)))/(t['name']+'.obj')
def is_ready(t):return obj(t).exists() and obj(t).with_suffix('.stamp').exists()
def has_syms(o):
    data=o.read_bytes()
    if data[:4]==b'\0\0\xff\xff':n,st=struct.unpack_from('<I',data,44)[0],56
    else:n,st=struct.unpack_from('<H',data,2)[0],20+struct.unpack_from('<H',data,16)[0]
    return b'.tgtsym' in data[st:st+n*40]
def local(t):
    pattern='panel367|comm_wire' if base(t) else a.local_igc
    return arch(t)=='spir64_gen' and pattern and re.search(pattern,t['name'])
@cache
def driver_fingerprint():
    h=hashlib.sha256()
    for file in sorted((root/'build/igc-driver').glob('*')):
        if file.suffix.lower() in ('.dll','.exe'):
            h.update(file.name.encode())
            with file.open('rb') as f:
                h.update(hashlib.file_digest(f,'sha256').digest())
    return h.hexdigest()
def pre(t):
    inp=obj(t);name=t['name']
    flags=['/nologo','/MD','-fsycl','-fsycl-targets='+arch(t),'-fsycl-device-code-split='+a.split,'-fsycl-max-parallel-link-jobs='+str(a.jobs)]
    if arch(t)=='spir64_gen':
        double=Path(t['path']).stem in xl or (not base(t) and a.grf and re.search(a.grf,name))
        flags+=['-Xsycl-target-backend=spir64_gen','-device dg2'+(' -options -doubleGRF' if double else '')]
    flags+=['-fsycl-link',str(inp)]
    fp=hashlib.sha256(inp.read_bytes()+repr([f for f in flags if 'parallel-link' not in f]).encode()).hexdigest()
    if local(t):fp+='-'+driver_fingerprint()
    return flags,fp
def base(t):return bool(a.variant_only and not re.search(a.variant_only,t['name']))
def wrapper(t):
    folder=root/'build'/'bundle-spir64-base' if jit(t) else root/'build'/('bundle-'+a.target+'-base') if base(t) else out
    return folder/t['name']/'a.obj'
def current(t):
    if not is_ready(t):return False
    if not has_syms(obj(t)):return True
    image=wrapper(t);stamp=image.with_suffix('.sha')
    return image.exists() and stamp.exists() and stamp.read_text()==pre(t)[1]
def build(t):
    if not has_syms(obj(t)):return True
    if base(t):return current(t)
    if current(t) and not a.force:return True
    wrapper(t).parent.mkdir(exist_ok=True)
    name=t['name'];start=time.perf_counter()
    image=wrapper(t);stamp=image.with_suffix('.sha')
    for f in [stamp,image]:f.unlink(missing_ok=True)
    cmd,fp=pre(t)
    log=logs/(name+'.txt')
    with log.open('wb') as f:
        f.write((sp.list2cmdline([icx]+cmd)+'\n').encode());f.flush()
        env=os.environ.copy()
        if local(t):
            alt=root/'build/igc-driver'
            if not (alt/'ocloc.exe').exists():raise RuntimeError('driver compiler unavailable')
            env['PATH']=str(alt)+';'+env['PATH']
            f.write(b'Intel DG2 driver compiler\n');f.flush()
        r=sp.run([icx]+cmd,cwd=image.parent,env=env,stdout=f,stderr=sp.STDOUT)
    ok=r.returncode==0 and image.exists() and image.stat().st_size>500
    if ok:stamp.write_text(fp)
    print(time.strftime('%T'),('OK' if ok else 'ERR'),name,'%.1f'%(time.perf_counter()-start),'s', image.stat().st_size if ok else 'see '+str(log),flush=True)
    return ok
dev=[t for t in tasks if t['kind'] in ('device','kernel','plugin')]
chosen=[t for t in dev if re.search(a.only,t['name'])]
if a.action=='status':
    ready=[t for t in chosen if is_ready(t)]
    missing=[t['name'] for t in ready if not current(t)]
    print('compiled',len(ready),'/',len(chosen),'with kernels',sum(has_syms(obj(t)) for t in ready),'incomplete images',len(missing))
    print(' '.join(missing));sys.exit(0)
if a.action in ('all','image'):
    print('Building images',a.target,a.variant,len(chosen),flush=True)
    futures=[];todo=chosen[:];end=time.monotonic()+a.wait
    with ThreadPoolExecutor(max_workers=a.j) as ex:
        while todo:
            for t in todo[:]:
                if is_ready(t):futures.append(ex.submit(build,t));todo.remove(t)
            if not todo or time.monotonic()>end:break
            time.sleep(2)
        ok=sum(f.result() for f in futures)
    print('Done',ok,'/',len(futures),'uncompiled',len(todo),flush=True)
    if ok!=len(futures) or (todo and not a.part):sys.exit(1)
if a.action in ('link','all'):
    bad=[t['name']for t in tasks if not is_ready(t)]
    if bad:sys.exit('missing compiler objects: '+str(bad))
    bad=[t['name'] for t in dev if not current(t)]
    if bad:sys.exit('missing images: '+str(bad))
    libs=['ze_loader.lib','dnnl.lib',str(Path(os.environ['ARCLUME_ONEAPI'])/'Library/lib/clang/23/lib/windows/clang_rt.builtins-x86_64.lib'),'ws2_32.lib','psapi.lib','advapi32.lib','bcrypt.lib','kernel32.lib','user32.lib','shell32.lib','ole32.lib','uuid.lib']
    args=['/NOLOGO','/MACHINE:X64','/SUBSYSTEM:CONSOLE','/OPT:REF','/INCREMENTAL:NO','/STACK:8388608','/MAP:build\\'+a.binary+'.map','/OUT:runtime\\'+a.binary+'.exe']
    args+=[str(obj(t).relative_to(root))for t in tasks]
    alt={};origin={}
    if a.alternate:
        assert a.target=='spir64_gen' and not a.jit and a.variant=='base'
        for component in [a.alternate,a.also_alternate]:
            if not component:continue
            assert re.fullmatch('[a-zA-Z0-9_-]{1,36}',component)
            data=json.loads((root/'logs'/('aot-'+component+'-wrap.json')).read_text('utf8'))
            for key,v in data.items():
                if not v.get('out_sha') or not re.search(a.overlay_only,key):continue
                if key in alt:raise RuntimeError('duplicate alternate for '+key)
                alt[key]=v;origin[key]=component
        if not alt:raise RuntimeError('no active images')
    def pick(t):
        im=wrapper(t);n=t['name']
        if n not in alt or not re.search(a.overlay_only,n) or not alt[n].get('out_sha'):return im
        dest=root/'build/alt'/origin[n]/n/'a.obj'
        if hashlib.sha256(im.read_bytes()).hexdigest()!=alt[n]['built_from']:raise RuntimeError('stale device wrapper '+n)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=alt[n]['out_sha']:raise RuntimeError('changed device wrapper '+n)
        print('AOT alternate',n,alt[n]['counts']['chosen'],flush=True)
        return dest
    args+=[str(pick(t).relative_to(root))for t in dev if has_syms(obj(t))]
    rsp=out/('link-'+a.binary+'.rsp')
    rsp.write_text(sp.list2cmdline(args+libs))
    r=sp.run(['link.exe','@'+str(rsp)])
    if not r.returncode:
        exe=root/'runtime'/(a.binary+'.exe')
        stamps={t['name']:obj(t).with_suffix('.stamp').read_text() for t in tasks}
        manifest=dict(exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),build_arguments=sys.argv[1:],target=a.target,variant=a.variant,alternate_units=origin,objects=stamps,
            images={t['name']:wrapper(t).with_suffix('.sha').read_text() if t['name']not in alt else alt[t['name']]['out_sha']for t in dev if has_syms(obj(t))})
        (root/'logs'/('binary-'+a.binary+'.json')).write_text(json.dumps(manifest,indent=2),'utf8')
    sys.exit(r.returncode)
