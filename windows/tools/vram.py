"""Optional, read-only Windows GPU Adapter Memory counters on the selected cards."""
import ctypes as C,re
D=C.WinDLL('pdh')
P=C.c_void_p
H=C.POINTER(P)
W=C.c_wchar_p
class Value(C.Structure):
    _fields_=[('status',C.c_uint32),('large',C.c_int64)]
def api(name,*types):
    f=getattr(D,'Pdh'+name)
    f.argtypes=types;f.restype=C.c_uint32
    return f
def checked(code):
    if code:raise OSError('PDH status 0x%08x'%code)
op=api('OpenQueryW',W,P,H)
add=api('AddEnglishCounterW',P,W,P,H)
collect=api('CollectQueryData',P)
read=api('GetFormattedCounterValue',P,C.c_uint32,P,C.POINTER(Value))
close=api('CloseQuery',P)
class AdapterMemory:
    def __init__(self,pair):
        self.handle=P()
        self.counters={}
        checked(op(None,None,C.byref(self.handle)))
        try:
            for bus,luid in pair:
                assert 0 <= bus <= 255
                assert re.fullmatch(r'[0-9a-fA-F]{8}:[0-9a-fA-F]{8}',luid)
                hi,lo=luid.upper().split(':')
                path=rf'\GPU Adapter Memory(luid_0x{hi}_0x{lo}_phys_0)'
                for prop in ('Dedicated Usage','Shared Usage','Total Committed'):
                    h=P()
                    code=add(self.handle,path+'\\'+prop,None,C.byref(h))
                    if code and prop=='Total Committed':continue
                    checked(code)
                    self.counters[bus,prop.split()[0].lower()+'_mib']=h
            checked(collect(self.handle))
        except Exception:
            self.close()
            raise
    def sample(self):
        if collect(self.handle):return {}
        out={}
        for (bus,k),h in self.counters.items():
            val=Value()
            if not read(h,0x400,None,C.byref(val))and val.status in (0,1)and val.large>=0:
                out.setdefault(bus,{})[k]=round(val.large/(1024*1024),2)
        return out
    def close(self):
        if self.handle:
            close(self.handle);self.handle=P()
