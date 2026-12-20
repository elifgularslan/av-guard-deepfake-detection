"""Read only the pinned SyncNet v2 state dictionary. No arbitrary global imports."""
from collections import OrderedDict
import hashlib
import io
import math
import pickle
import struct
import numpy as np

PIN = '961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442'
TYPES = {'FloatStorage':'<f4','LongStorage':'<i8','DoubleStorage':'<f8',
         'IntStorage':'<i4','HalfStorage':'<f2','ByteStorage':'u1'}


def _tensor(storage, offset, size, stride, *metadata):
    return storage, int(offset), tuple(size), tuple(stride)


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if module=='collections' and name=='OrderedDict':
            return OrderedDict
        if module=='torch' and name in TYPES:
            return TYPES[name]
        if module=='torch._utils' and name in ('_rebuild_tensor','_rebuild_tensor_v2'):
            return _tensor
        if module=='torch._utils' and name=='_rebuild_parameter':
            return lambda tensor,*args: tensor
        raise pickle.UnpicklingError(f'Unsupported model symbol: {module}.{name}')

    def persistent_load(self, pid):
        tag,dtype,key,location,count,view=pid
        if tag!='storage' or dtype not in TYPES.values() or view is not None:
            raise ValueError('Unexpected storage descriptor')
        spec=(np.dtype(dtype),int(count))
        if spec[1]<0 or self.specs.setdefault(key,spec)!=spec:
            raise ValueError('Invalid storage length')
        return key


def _decode(raw):
    f=io.BytesIO(raw)
    specs={}
    def read():
        reader=_Reader(f,encoding='latin1')
        reader.specs=specs
        return reader.load()
    if read()!=0x1950A86A20F9469CFC6C or read()!=1001:
        raise ValueError('Unsupported legacy header')
    if not read().get('little_endian'):
        raise ValueError('Unsupported byte order')
    state=read()
    keys=read()
    if not isinstance(state,dict) or len(keys)!=len(specs) or set(keys)!=set(specs):
        raise ValueError('Invalid SyncNet state')
    blocks={}
    for key in keys:
        dtype,count=specs[key]
        if struct.unpack('<q',f.read(8))[0]!=count:
            raise ValueError('Storage length mismatch')
        blocks[key]=np.frombuffer(raw,dtype,count=count,offset=f.tell())
        f.seek(dtype.itemsize*count,1)
    if f.tell()!=len(raw):
        raise ValueError('Unexpected trailing bytes')
    arrays={}
    for name,(key,offset,size,stride) in state.items():
        data=blocks[key]
        if len(size)!=len(stride) or offset<0 or any(n<=0 for n in size) or any(s<0 for s in stride):
            raise ValueError('Invalid tensor dimensions')
        if math.prod(size)>len(data) or offset+sum((n-1)*s for n,s in zip(size,stride))>=len(data):
            raise ValueError('Out of range tensor')
        arrays[name]=np.ndarray(size,dtype=data.dtype,buffer=data,offset=offset*data.itemsize,
                                strides=tuple(s*data.itemsize for s in stride)).copy()
    return arrays


def load_pinned(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PIN:
        raise ValueError('Not the verified SyncNet v2 file')
    arrays=_decode(raw)
    import torch
    return {key:torch.from_numpy(value) for key,value in arrays.items()}
