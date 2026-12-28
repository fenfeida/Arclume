"""Optional Intel graphics compiler from the signed, installed driver store. No elevation."""
import ctypes
from pathlib import Path
import os
import shutil
import winreg

def locate():
    api=ctypes.WinDLL("setupapi",use_last_error=True).SetupGetInfDriverStoreLocationW
    api.argtypes=[ctypes.c_wchar_p,ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_wchar_p,ctypes.c_uint,ctypes.c_void_p]
    display=r'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    system=Path(os.environ['SystemRoot'])
    store=(system/'System32/DriverStore/FileRepository').resolve()
    options=set()
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,display) as cat:
        for i in range(winreg.QueryInfoKey(cat)[0]):
            key=winreg.EnumKey(cat,i)
            if not key.isdecimal():continue
            try:
                with winreg.OpenKey(cat,key) as device:
                    if "VEN_8086&DEV_56A0" not in winreg.QueryValueEx(device,"MatchingDeviceId")[0].upper():
                        continue
                    inf=winreg.QueryValueEx(device,"InfPath")[0]
                buf=ctypes.create_unicode_buffer(32768)
                if api(str(system/'INF'/inf),None,None,buf,len(buf),None):
                    path=Path(buf.value).resolve().parent
                    if path.is_relative_to(store) and (path/'igc64.dll').is_file():options.add(path)
            except OSError:continue
    return next(iter(options)) if len(options)==1 else None

def stage():
    source=locate()
    if not source:return False
    root=Path(__file__).resolve().parents[1]
    tools=Path(os.environ.get('ARCLUME_ONEAPI',root/'tools/oneapi'))
    files=[source/n for n in ('igc64.dll','igc-default64.dll','igc-fallback64.dll','igdfcl64.dll','iga64.dll')]
    files.extend([tools/'bin'/f for f in ('ocloc64.dll','ocloc.exe')])
    if not all(p.is_file()for p in files):return False
    target=root/'build/igc-driver'
    target.mkdir(exist_ok=True,parents=True)
    for f in files:shutil.copyfile(f,target/f.name)
    return True

if __name__=='__main__':
    print("AOT backend:", "installed driver" if stage() else "oneAPI toolkit")
