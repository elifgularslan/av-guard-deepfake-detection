import pickle
import struct
import unittest
from unittest.mock import Mock
from . import b2_legacy as b


def fixture():
    # Protocol 2 fixture with a persistent FloatStorage and a 2x2 matrix.
    header=b''.join(pickle.dumps(x,2) for x in
                    [0x1950A86A20F9469CFC6C,1001,{'little_endian':True}])
    state=(b'\x80\x02}U\x01wctorch._utils\n_rebuild_tensor_v2\n(('
           b'U\x07storagectorch\nFloatStorage\nU\x01kU\x03cpuK\x04NtQ'
           b'K\x00K\x02K\x02\x86K\x02K\x01\x86\x89ccollections\nOrderedDict\n)RtRs.')
    return header+state+pickle.dumps(['k'],2)+struct.pack('<q4f',4,1,2,3,4)


class LegacyTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(b._decode(fixture())['w'].tolist(),[[1,2],[3,4]])

    def test_reject_unpinned(self):
        p=Mock()
        p.read_bytes.return_value=fixture()
        with self.assertRaises(ValueError):
            b.load_pinned(p)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            b._decode(fixture()[:-1])

    def test_unknown_symbol(self):
        with self.assertRaises(pickle.UnpicklingError):
            b._decode(fixture().replace(b'FloatStorage',b'UnknownStorage'))
