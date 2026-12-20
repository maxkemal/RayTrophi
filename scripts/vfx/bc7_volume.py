"""Small, dependency-light BC7 mode-6 encoder for offline VFX payloads.

The encoder emits one independent mode-6 block for every 4x4 RGBA tile.  It
uses min/max endpoints and chooses the nearest four-bit interpolation index;
the implementation is deliberately deterministic and vectorised across all
blocks.  BC7 data is linear UNORM here (never sRGB).
"""

from __future__ import annotations

import numpy as np


def _put_bits(out: np.ndarray, values: np.ndarray, offset: int, width: int) -> None:
    """OR equally positioned little-endian bit fields into all blocks."""
    values = np.asarray(values, dtype=np.uint16)
    for bit in range(width):
        out[:, (offset + bit) >> 3] |= (
            ((values >> bit) & 1).astype(np.uint8) << ((offset + bit) & 7)
        )


def encode(rgba: np.ndarray) -> bytes:
    """Encode an HxWx4 uint8 image as BC7 mode-6 blocks."""
    image = np.asarray(rgba)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError("rgba must have dtype uint8 and shape (H, W, 4)")
    height, width, _ = image.shape
    if not height or not width or height % 4 or width % 4:
        raise ValueError("width and height must be non-zero multiples of 4")

    # (block, texel, channel), with texels in BC raster order.
    blocks = image.reshape(height // 4, 4, width // 4, 4, 4)
    blocks = blocks.transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)
    lo = blocks.min(axis=1).astype(np.uint16)
    hi = blocks.max(axis=1).astype(np.uint16)

    # Mode 6 stores seven endpoint bits plus one shared p-bit.  Pick the p-bit
    # that minimizes the quantisation error independently for each endpoint.
    def quantize(endpoint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        choices = []
        errors = []
        for pbit in (0, 1):
            q = np.clip(np.rint((endpoint.astype(np.float32) - pbit) / 2), 0, 127)
            value = 2 * q + pbit
            choices.append(q.astype(np.uint8))
            errors.append(np.square(value - endpoint).sum(axis=1))
        selected = (errors[1] < errors[0])
        quantized = np.where(selected[:, None], choices[1], choices[0])
        return quantized, selected.astype(np.uint8)

    lo7, lp = quantize(lo)
    hi7, hp = quantize(hi)
    lo8 = (lo7.astype(np.uint16) << 1) | lp[:, None]
    hi8 = (hi7.astype(np.uint16) << 1) | hp[:, None]

    # Pick the closest interpolated value per texel.  Mode 6 has four-bit
    # indices and weights 0..15; texel zero is the three-bit anchor index.
    weights = np.array([0, 4, 9, 13, 17, 21, 26, 30,
                        34, 38, 43, 47, 51, 55, 60, 64], dtype=np.uint16)
    ramp = ((lo8[:, None, :] * (64 - weights)[None, :, None] +
             hi8[:, None, :] * weights[None, :, None] + 32) // 64)
    error = ((blocks.astype(np.int32)[:, :, None, :] -
              ramp.astype(np.int32)[:, None, :, :]) ** 2).sum(axis=3)
    indices = error.argmin(axis=2).astype(np.uint8)

    # The first texel is the mode-6 anchor and has only three index bits.
    # Swap endpoints for blocks whose best anchor index would not fit.
    swap = indices[:, 0] > 7
    if np.any(swap):
        lo7[swap], hi7[swap] = hi7[swap].copy(), lo7[swap].copy()
        lo8[swap], hi8[swap] = hi8[swap].copy(), lo8[swap].copy()
        lp[swap], hp[swap] = hp[swap].copy(), lp[swap].copy()
        indices[swap] = 15 - indices[swap]

    encoded = np.zeros((blocks.shape[0], 16), dtype=np.uint8)
    # Mode 6 prefix in stream order: six zero bits followed by a one.
    _put_bits(encoded, np.full(blocks.shape[0], 0x40, np.uint8), 0, 7)
    bit = 7
    # Endpoint fields are interleaved by channel: R0,R1,G0,G1,B0,B1,A0,A1.
    for channel in range(4):
        _put_bits(encoded, lo7[:, channel], bit, 7)
        bit += 7
        _put_bits(encoded, hi7[:, channel], bit, 7)
        bit += 7
    _put_bits(encoded, lp, bit, 1)
    bit += 1
    _put_bits(encoded, hp, bit, 1)
    bit += 1
    _put_bits(encoded, indices[:, 0] & 7, bit, 3)
    bit += 3
    for texel in range(1, 16):
        _put_bits(encoded, indices[:, texel], bit, 4)
        bit += 4
    assert bit == 128
    return encoded.tobytes()


def decode(data: bytes, width: int, height: int) -> np.ndarray:
    """Decode BC7 through Pillow's independent BCn decoder (test/helper use)."""
    if width <= 0 or height <= 0 or width % 4 or height % 4:
        raise ValueError("width and height must be non-zero multiples of 4")
    expected = (width // 4) * (height // 4) * 16
    if len(data) != expected:
        raise ValueError("invalid BC7 payload length")
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on test environment
        raise RuntimeError("Pillow is required for BC7 decoding") from exc
    image = Image.frombytes("RGBA", (width, height), data, "bcn", (7, "BC7"))
    return np.asarray(image, dtype=np.uint8)
