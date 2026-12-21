"""Lossless protocol adapter for the model's original CROG binary PNG mask.

Only model output and registered image dimensions enter here. No target size,
identity, appearance rule, ROI, candidate changes or simulator truth is used.
"""
import base64
import binascii
import hashlib
import io
import struct

from PIL import Image


def predicted_target_mask(inference, width, height):
    if (type(width) is not int or type(height) is not int or
            not 1 <= width <= 1280 or not 1 <= height <= 720 or width * height > 921600):
        raise ValueError('CROG environment dimensions are invalid')
    if (inference.get('image_width') != width or inference.get('image_height') != height or
            inference.get('pixel_origin') != 'top_left' or inference.get('candidate_source') != 'model'):
        raise ValueError('CROG model mask does not match the registered frame')
    encoded = inference.get('mask_png_base64')
    if not isinstance(encoded, str) or not encoded or len(encoded) > 1400000:
        raise ValueError('CROG binary mask PNG is absent or oversized')
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('CROG binary mask Base64 is invalid') from exc
    if (len(raw) < 33 or raw[:8] != b'\x89PNG\r\n\x1a\n' or
            raw[12:16] != b'IHDR' or struct.unpack('>II', raw[16:24]) != (width, height)):
        raise ValueError('CROG mask must be a PNG of the registered dimensions')
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != 'PNG' or image.mode != 'L' or image.size != (width, height):
            raise ValueError('CROG mask must remain the original 8-bit grayscale PNG')
        pixels = image.tobytes()
    if any(value not in (0, 255) for value in pixels):
        raise ValueError('CROG mask contains non-binary pixels')
    packed = bytearray((width * height + 7) // 8)
    for index, value in enumerate(pixels):
        if value:
            packed[index // 8] |= 1 << (7 - index % 8)
    return dict(encoding='bitpack_msb_row_major', width=width, height=height,
        data_base64=base64.b64encode(packed).decode('ascii'),
        sha256=hashlib.sha256(packed).hexdigest())
