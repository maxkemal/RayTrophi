"""Windows-only D3D11 smoke test for the texture_bc45 compute encoder.

The test deliberately uses ctypes instead of a Python graphics package.  It is
safe to run on build machines without D3D11 or without the optional CSO: those
cases are skipped.  The shader contract is a uint2 R8/R8G8 texture, a raw UAV,
and four uint32 constants (width, height, channels, retry). BC7 uses t1-t3.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import struct
import unittest


ROOT = Path(__file__).resolve().parents[2]
CSO = ROOT / "RayTrophiStudio/source/shaders/texture_bc45.cso"


def _u8(value: int) -> int:
    return max(0, min(255, int(value)))


def _decode_bc4(block: bytes) -> list[int]:
    a0, a1 = block[:2]
    table = [a0, a1]
    if a0 > a1:
        table += [(6 * a0 + a1 + 3) // 7, (5 * a0 + 2 * a1 + 3) // 7,
                  (4 * a0 + 3 * a1 + 3) // 7, (3 * a0 + 4 * a1 + 3) // 7,
                  (2 * a0 + 5 * a1 + 3) // 7, (a0 + 6 * a1 + 3) // 7]
    else:
        table += [(4 * a0 + a1 + 2) // 5, (3 * a0 + 2 * a1 + 2) // 5,
                  (2 * a0 + 3 * a1 + 2) // 5, (a0 + 4 * a1 + 2) // 5, 0, 255]
    bits = int.from_bytes(block[2:8], "little")
    return [table[(bits >> (3 * i)) & 7] for i in range(16)]


def _decode_bc(data: bytes, width: int, height: int, channels: int) -> list[list[int]]:
    block_bytes = 8 * channels
    out = [[0] * (width * channels) for _ in range(height)]
    for by in range((height + 3) // 4):
        for bx in range((width + 3) // 4):
            offset = (by * ((width + 3) // 4) + bx) * block_bytes
            planes = [_decode_bc4(data[offset + i * 8:offset + (i + 1) * 8])
                      for i in range(channels)]
            for iy in range(4):
                for ix in range(4):
                    x, y = bx * 4 + ix, by * 4 + iy
                    if x < width and y < height:
                        for c in range(channels):
                            out[y][x * channels + c] = planes[c][iy * 4 + ix]
    return out


class _D3D11:
    # D3D11 constants used by this small probe.
    DEV_BGRA = 0x20
    USAGE_DEFAULT, USAGE_STAGING = 0, 3
    CPU_READ = 0x20000
    BIND_SRV, BIND_UAV, RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS = 8, 128, 0x20
    FORMAT_R8_UINT, FORMAT_R8G8_UINT = 62, 50
    FORMAT_R32_TYPELESS, FORMAT_UNKNOWN = 39, 0
    SRV_DIM_TEXTURE2D, UAV_DIM_BUFFER = 4, 1
    UAV_FLAG_RAW = 1
    MAP_READ = 1

    def __init__(self):
        self.d3d11 = ctypes.WinDLL("d3d11.dll")
        self.dev = ctypes.c_void_p()
        self.ctx = ctypes.c_void_p()
        create = self.d3d11.D3D11CreateDevice
        create.restype = ctypes.c_long
        # Adapter=null, hardware, flags, feature-levels=null, SDK 7.
        hr = create(None, 1, None, self.DEV_BGRA, None, 0, 7,
                    ctypes.byref(self.dev), None, ctypes.byref(self.ctx))
        if hr < 0:
            raise RuntimeError(f"D3D11CreateDevice HRESULT 0x{hr & 0xffffffff:08x}")

    @staticmethod
    def call(obj, index, restype, *args):
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        # COM methods are all stdcall on 32-bit and the Windows x64 ABI on
        # current hosts.  Treating arguments as pointer-sized slots keeps this
        # tiny probe independent of ctypes' temporary byref() argument types.
        fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p,
                                *([ctypes.c_void_p] * len(args)))(vtable[index])
        converted = []
        for arg in args:
            if arg is None:
                converted.append(ctypes.c_void_p())
            elif isinstance(arg, int):
                converted.append(ctypes.c_void_p(arg))
            else:
                converted.append(ctypes.cast(arg, ctypes.c_void_p))
        return fn(obj, *converted)

    def release(self, obj):
        if obj:
            self.call(obj, 2, ctypes.c_ulong)

    def __del__(self):
        self.release(getattr(self, "ctx", None))
        self.release(getattr(self, "dev", None))

    def run(self, pixels, width, height, channels, candidates=()):
        # Kept local so all COM objects are released before the next case.
        class Tex(ctypes.Structure):
            _fields_ = [("Width", ctypes.c_uint), ("Height", ctypes.c_uint),
                        ("MipLevels", ctypes.c_uint), ("ArraySize", ctypes.c_uint),
                        ("Format", ctypes.c_uint), ("SampleCount", ctypes.c_uint),
                        ("SampleQuality", ctypes.c_uint), ("Usage", ctypes.c_uint),
                        ("BindFlags", ctypes.c_uint), ("CPUAccessFlags", ctypes.c_uint),
                        ("MiscFlags", ctypes.c_uint)]
        class Buf(ctypes.Structure):
            _fields_ = [("ByteWidth", ctypes.c_uint), ("Usage", ctypes.c_uint),
                        ("BindFlags", ctypes.c_uint), ("CPUAccessFlags", ctypes.c_uint),
                        ("MiscFlags", ctypes.c_uint), ("StructureByteStride", ctypes.c_uint)]
        class Sub(ctypes.Structure):
            _fields_ = [("pSysMem", ctypes.c_void_p), ("SysMemPitch", ctypes.c_uint),
                        ("SysMemSlicePitch", ctypes.c_uint)]
        class SRV(ctypes.Structure):
            _fields_ = [("Format", ctypes.c_uint), ("ViewDimension", ctypes.c_uint),
                        ("MostDetailedMip", ctypes.c_uint), ("MipLevels", ctypes.c_uint)]
        class UAV(ctypes.Structure):
            _fields_ = [("Format", ctypes.c_uint), ("ViewDimension", ctypes.c_uint),
                        ("FirstElement", ctypes.c_uint), ("NumElements", ctypes.c_uint),
                        ("Flags", ctypes.c_uint)]
        class Mapped(ctypes.Structure):
            _fields_ = [("pData", ctypes.c_void_p), ("RowPitch", ctypes.c_uint),
                        ("DepthPitch", ctypes.c_uint)]

        dev = self.dev
        tex = ctypes.c_void_p(); srv = ctypes.c_void_p(); out = ctypes.c_void_p()
        uav = ctypes.c_void_p(); readback = ctypes.c_void_p(); cb = ctypes.c_void_p()
        shader = ctypes.c_void_p()
        def make_view(fmt, data, pitch):
            tex = ctypes.c_void_p()
            srv = ctypes.c_void_p()
            desc = Tex(width, height, 1, 1, fmt, 1, 0, self.USAGE_DEFAULT,
                       self.BIND_SRV, 0, 0)
            source = ctypes.create_string_buffer(data)
            sub = Sub(ctypes.cast(source, ctypes.c_void_p), pitch, len(data))
            if self.call(dev, 5, ctypes.c_long, ctypes.byref(desc), ctypes.byref(sub),
                         ctypes.byref(tex)) < 0:
                raise RuntimeError("CreateTexture2D failed")
            hr = self.call(dev, 7, ctypes.c_long, tex, None, ctypes.byref(srv))
            self.release(tex)
            if hr < 0:
                raise RuntimeError("CreateShaderResourceView failed")
            return srv

        views = (ctypes.c_void_p * 4)()
        if channels == 4:
            views[1] = make_view(28, pixels, width * 4)
            for i, data in enumerate(candidates):
                views[i + 2] = make_view(98, data, width * 4)
        else:
            fmt = self.FORMAT_R8_UINT if channels == 1 else self.FORMAT_R8G8_UINT
            views[0] = make_view(fmt, pixels, width * channels)
        block_count = ((width + 3) // 4) * ((height + 3) // 4)
        output_size = block_count * (8 if channels == 1 else 16)
        bd = Buf(output_size, self.USAGE_DEFAULT, self.BIND_UAV, 0,
                 self.RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0)
        if self.call(dev, 3, ctypes.c_long, ctypes.byref(bd), None, ctypes.byref(out)) < 0:
            raise RuntimeError("CreateBuffer output failed")
        ud = UAV(self.FORMAT_R32_TYPELESS, self.UAV_DIM_BUFFER, 0,
                 output_size // 4, self.UAV_FLAG_RAW)
        if self.call(dev, 8, ctypes.c_long, out, ctypes.byref(ud), ctypes.byref(uav)) < 0:
            raise RuntimeError("CreateUnorderedAccessView failed")
        rd = Buf(output_size, self.USAGE_STAGING, 0, self.CPU_READ, 0, 0)
        if self.call(dev, 3, ctypes.c_long, ctypes.byref(rd), None, ctypes.byref(readback)) < 0:
            raise RuntimeError("CreateBuffer readback failed")
        cbd = Buf(16, self.USAGE_DEFAULT, 4, 0, 0, 0)
        constants = (ctypes.c_uint * 4)(width, height, channels, int(len(candidates) == 2))
        csub = Sub(ctypes.cast(constants, ctypes.c_void_p), 16, 16)
        if self.call(dev, 3, ctypes.c_long, ctypes.byref(cbd), ctypes.byref(csub), ctypes.byref(cb)) < 0:
            raise RuntimeError("CreateBuffer constants failed")
        code = CSO.read_bytes()
        blob = (ctypes.c_ubyte * len(code)).from_buffer_copy(code)
        if self.call(dev, 18, ctypes.c_long, ctypes.cast(blob, ctypes.c_void_p),
                     len(code), None, ctypes.byref(shader)) < 0:
            raise RuntimeError("CreateComputeShader failed")
        context = self.ctx
        self.call(context, 67, None, 0, 4, views)
        self.call(context, 68, None, 0, 1, ctypes.byref(uav), None)
        self.call(context, 69, None, shader, None, 0)
        self.call(context, 71, None, 0, 1, ctypes.byref(cb))
        self.call(context, 41, None, (width + 31) // 32, (height + 31) // 32, 1)
        self.call(context, 47, None, readback, out)
        mapped = Mapped()
        self.call(context, 14, ctypes.c_long, readback, 0, self.MAP_READ, 0, ctypes.byref(mapped))
        result = ctypes.string_at(mapped.pData, output_size)
        self.call(context, 15, None, readback, 0)
        for obj in (shader, cb, readback, uav, out, *views):
            self.release(obj)
        return result


@unittest.skipUnless(os.name == "nt", "D3D11 smoke test is Windows-only")
class TextureBcGpuTests(unittest.TestCase):
    def test_bc7_gpu_quality_retry(self):
        d3d = _D3D11()
        # BC7 mode 6 with both endpoints and P bits identical.
        black = (1 << 6).to_bytes(16, "little")
        white = ((1 << 65) - (1 << 6)).to_bytes(16, "little")
        pixels = (bytes(16) + bytes([255]) * 16) * 4
        data = d3d.run(pixels, 8, 4, 4, [black * 2])
        self.assertEqual(struct.unpack("<8I", data),
                         (0, 0, 0, 0, 48 * 255**2, 16 * 255**2, 255, 0))
        data = d3d.run(pixels, 8, 4, 4, [black * 2, white * 2])
        self.assertEqual(struct.unpack("<8I", data), (0, 0, 0, 0, 0, 0, 0, 1))

    def test_bc45_constant_ramp_and_npot(self):
        if not CSO.exists():
            self.skipTest(f"optional shader missing: {CSO}")
        try:
            d3d = _D3D11()
        except (OSError, RuntimeError) as exc:
            self.skipTest(str(exc))
        cases = [(1, 1), (2, 1), (8, 8), (17, 9), (129, 67)]
        for channels in (1, 2):
            for width, height in cases:
                constant = bytes([73, 191][:channels]) * (width * height)
                blocks = d3d.run(constant, width, height, channels)
                self.assertEqual(bytes(sum(_decode_bc(blocks, width, height, channels), [])),
                                 constant)
                ramp = bytes((x * 255 // max(1, width - 1) for y in range(height)
                              for x in range(width) for _ in range(channels)))
                if channels == 2:
                    ramp = bytes(v for y in range(height) for x in range(width)
                                 for v in (x * 255 // max(1, width - 1),
                                           y * 255 // max(1, height - 1)))
                encoded = d3d.run(ramp, width, height, channels)
                decoded = _decode_bc(encoded, width, height, channels)
                error = max(abs(decoded[y][x * channels + c] - ramp[(y * width + x) * channels + c])
                            for y in range(height) for x in range(width) for c in range(channels))
                self.assertLessEqual(error, 32, (channels, width, height, error))


if __name__ == "__main__":
    unittest.main()
