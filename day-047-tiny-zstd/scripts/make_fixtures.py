"""Build the decoder test fixtures in tests/data with libzstd (python-zstandard).

Inputs: a slice of Go's net/http sources (BSD-licensed text), a seeded
structured binary, and edge cases. Each .zst is libzstd's encoding.
"""
import glob, os, random, sys
import zstandard as z

out = sys.argv[1] if len(sys.argv) > 1 else "tests/data"
os.makedirs(out, exist_ok=True)

def put(name, data):
    with open(os.path.join(out, name), "wb") as f:
        f.write(data)

files = sorted(glob.glob("/usr/local/go/src/net/http/*.go"))
text = b"".join(open(f, "rb").read() for f in files)[:160_000]
put("text.txt", text)

rng = random.Random(47)
binary = bytearray()
words = [bytes(rng.randrange(256) for _ in range(rng.randrange(3, 12))) for _ in range(300)]
while len(binary) < 60_000:
    r = rng.random()
    if r < 0.5:
        binary += rng.choice(words)
    elif r < 0.8:
        binary += (rng.randrange(1 << 20)).to_bytes(4, "little")
    else:
        binary += bytes(rng.randrange(256) for _ in range(rng.randrange(1, 40)))
binary = bytes(binary[:60_000])
put("binary.bin", binary)

for lvl in (-5, 1, 3, 9, 19):
    put(f"text.l{lvl}.zst", z.ZstdCompressor(level=lvl, write_checksum=True).compress(text))
put("binary.l6.zst", z.ZstdCompressor(level=6, write_checksum=True).compress(binary))
p = z.ZstdCompressionParameters.from_level(22, window_log=20)
put("binary.l22.zst", z.ZstdCompressor(compression_params=p).compress(binary))
# a streamed frame: no content size, so a window descriptor instead
co = z.ZstdCompressor(level=4, write_content_size=False)
o = co.compressobj()
put("text.nosize.zst", o.compress(text) + o.flush())

# dictionaries: trained (formatted) and raw content
samples = [open(f, "rb").read() for f in files[:60]]
d = z.train_dictionary(8192, samples)
put("http.dict", d.as_bytes())
small = open(files[-3], "rb").read()[:8000]
put("small.txt", small)
put("small.dict.zst", z.ZstdCompressor(level=7, dict_data=d, write_checksum=True).compress(small))
raw = z.ZstdCompressionDict(text[:40_000], dict_type=z.DICT_TYPE_RAWCONTENT)
put("raw.dict", text[:40_000])
put("small.rawdict.zst", z.ZstdCompressor(level=5, dict_data=raw).compress(small))

# edge cases
put("empty.zst", z.ZstdCompressor(level=3).compress(b""))
zeros = bytes(300_000)
put("zeros.zst", z.ZstdCompressor(level=3, write_checksum=True).compress(zeros))
multi = (z.ZstdCompressor(level=1).compress(b"first frame ") +
         b"\x5a\x2a\x4d\x18" + (7).to_bytes(4, "little") + b"skipped" +
         z.ZstdCompressor(level=12).compress(b"second frame " * 400))
put("multi.zst", multi)
print("wrote fixtures to", out)
