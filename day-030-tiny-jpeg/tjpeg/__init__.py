"""tiny-jpeg: a JPEG encoder and decoder from scratch, bit-exact with libjpeg-turbo."""

from .decoder import JPEGError, decode, parse
from .encoder import encode

__all__ = ["JPEGError", "decode", "encode", "parse"]
__version__ = "0.1.0"
