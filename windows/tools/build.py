from pathlib import Path
import os,sys,json,time,hashlib,subprocess,threading,concurrent.futures as cf,argparse,re,shutil,ctypes
root=Path(__file__).resolve().parent.parent;os.chdir(root)
for folder in ['build','logs','runtime']:Path(folder).mkdir(exist_ok=True)
ap=argparse.ArgumentParser()
ap.add_argument('action',nargs='?',default='compile',choices=['compile','link','status','all'])
ap.add_argument('-j',default=2,type=int)
ap.add_argument('--kinds',default='plugin,kernel,device,host,win')
ap.add_argument('--only',default='')
ap.add_argument('--force',action='store_true')
ap.add_argument('--target',default='spir64')
ap.add_argument('--binary',default='s842')
a=ap.parse_args()
objs=Path('build/obj-'+a.target);objs.mkdir(exist_ok=True)
logs=Path('logs')/('compile-'+a.target);logs.mkdir(exist_ok=True)
tasks=json.loads(Path('targets.json').read_text())
tasks+=[dict(name='win_'+p.stem,kind='win',path=str(p)) for p in sorted(Path('app').glob('*.cpp')) if p.name not in ['devices.cpp','probe.cpp']]
includes=['app','vendor/include/oneapi/dnnl','src/src/b-line/include','src/src/b-line/src/kernels','src/sprint616/src','src/night322/src','src/opt117/src','src/night282/src','src/src/b-line/src/arch/qwen38','src/src/b-line/src/arch/common','src/src/b-line/src/rt','src/src/b-line/src/core']
flags=['/nologo','/std:c++20','/EHsc','/MD','/bigobj','/DNOMINMAX','/DWIN32_LEAN_AND_MEAN','/DNDEBUG','/D_CRT_SECURE_NO_WARNINGS','/D_SILENCE_ALL_CXX20_DEPRECATION_WARNINGS','/utf-8','/O2','/Gy','/Gw','-Wno-unknown-attributes','-Wno-unused-command-line-argument','-Wno-deprecated-declarations','-Wno-ignored-attributes']+['/I'+p for p in includes]
sycl=['-fsycl','-fsycl-targets='+a.target,'-fsycl-device-code-split=per_kernel']
icx=shutil.which('icx.exe')
if not icx or not os.environ.get('VCToolsInstallDir'):sys.exit('call env.cmd first')
def obj(t):return objs/(t['name']+'.obj')
def command(t):
    inp=Path(t['path']) if t['kind']=='win' else Path('src')/t['path']
    fs=flags[:]
    if a.target=='spir64_gen':
        fs[fs.index('/EHsc')]='/EHs'
        if t['kind'] in ['kernel','plugin','device']:fs+=['/clang:-O3']

    if t['kind'] in ['kernel','plugin','device']:fs+=sycl
    else:fs+=['/fp:precise']
    if inp.name in ['dg2_xmx.cpp','pf718.cpp','vit.cpp']:fs+=['/fp:precise','/clang:-ffp-contract=off']
    if t['kind']=='host' and inp.name in ('moe_cpu.cpp','dense_store.cpp','pack.cpp'):fs+=['/arch:AVX2']
    return [icx,*fs,'/c',str(inp),'/Fo'+str(obj(t))]
def shared_inputs():
    # The same code is used by the engine and several overlay translation units.
    h=hashlib.sha256()
    for directory in ('src','app','vendor/include'):
        for path in sorted(Path(directory).rglob('*')):
            if path.suffix not in ('.h','.hpp','.inc') or path.name=='igcl_api.h':
                continue
            h.update(path.as_posix().encode()+b"\0")
            h.update(hashlib.sha256(path.read_bytes()).digest())
    h.update(Path('tools/oneapi-lock.json').read_bytes())
    with open(icx,'rb') as f:
        h.update(hashlib.file_digest(f,'sha256').digest())
    for k in ('WindowsSDKVersion','VCToolsVersion'):
        h.update(os.environ.get(k,'').encode())
    return h.digest()
common=shared_inputs()
def fingerprint(t):
    cmd=command(t)
    digest=hashlib.sha256(common+'\n'.join(cmd[1:]).encode())
    digest.update(Path(cmd[-2]).read_bytes())
    return digest.hexdigest()
def ready(t):
    o=obj(t);stamp=o.with_suffix('.stamp')
    return o.exists() and stamp.exists() and stamp.read_text()==fingerprint(t)
def compile_one(t):
    name=t['name'];o=obj(t);stamp=o.with_suffix('.stamp')
    if ready(t) and not a.force:return True
    if stamp.exists():stamp.unlink()
    fp=fingerprint(t);cmd=command(t);start=time.time()
    with (logs/(name+'.log')).open('wb') as out:
        out.write((subprocess.list2cmdline(cmd)+'\n').encode());out.flush()
        r=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
    ok=r.returncode==0 and o.exists()
    if ok:stamp.write_text(fp)
    print(time.strftime('%T'),('OK ' if ok else 'ERR'),'%6.1f'%(time.time()-start),name, r.returncode if not ok else '',flush=True)
    return ok
def matches(t):return t['kind'] in a.kinds.split(',') and re.search(a.only,t['name'])
chosen=[t for t in tasks if matches(t)]
if a.action=='status':
    for k in ['host','device','kernel','plugin','win']:
        items=[t for t in chosen if t['kind']==k]
        fails=[t for t in items if not ready(t)]
        print(k,len(items)-len(fails),'/',len(items),' '.join(t['name'].split('_')[-1] for t in fails))
    sys.exit()
if a.action in ('compile','all'):
    print('Compile',len(chosen),'units with',a.j,'workers',a.target,flush=True)
    with cf.ThreadPoolExecutor(max_workers=a.j) as ex:
        results=list(ex.map(compile_one,chosen))
    print('Finished:',sum(results),'/',len(results),flush=True)
    if not all(results):sys.exit(1)
if a.action in ('link','all'):
    bad=[t['name'] for t in tasks if not ready(t)]
    if bad:sys.exit('Rebuild needed: '+str(bad))
    args=['/nologo','/std:c++20','/EHsc','/MD',*sycl,'-fsycl-max-parallel-link-jobs=5']
    if a.target.endswith('_gen'):args+=['-Xsycl-target-backend='+a.target,'-device dg2']
    libs=['ze_loader.lib','dnnl.lib',str(Path(os.environ['ARCLUME_ONEAPI'])/'Library/lib/clang/23/lib/windows/clang_rt.builtins-x86_64.lib'),'ws2_32.lib','psapi.lib','advapi32.lib','bcrypt.lib']
    args+=['/Fe:runtime\\'+a.binary+'.exe',*[str(obj(t)) for t in tasks],*libs,'/link','/OPT:REF','/INCREMENTAL:NO','/STACK:8388608','/MAP:build\\'+a.binary+'.map']
    p=Path('build/link-'+a.target+'.rsp')
    p.write_text(subprocess.list2cmdline(args))
    r=subprocess.run([icx,'@'+str(p)])
    sys.exit(r.returncode)
