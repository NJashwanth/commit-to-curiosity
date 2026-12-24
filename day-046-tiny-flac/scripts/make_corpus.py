#!/usr/bin/env python3
"""Build the test corpus in corpus/ (not committed).

Music is composed here as MIDI (seeded, so it is the same every run) and
rendered by FluidSynth with the FluidR3 General MIDI soundfont; speech comes
from espeak-ng; tones, noise and edge cases come from ffmpeg and from this
script. Needs fluidsynth, fluid-soundfont-gm, espeak-ng and ffmpeg.
"""
import os
import random
import struct
import subprocess
import sys
import wave

OUT = sys.argv[1] if len(sys.argv) > 1 else "corpus"
SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
os.makedirs(OUT, exist_ok=True)


def run(*cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def midi(path, tracks, tpq=480, tempo=500000):
    """tracks: list of (channel, program, [(start_tick, dur_ticks, note, vel)])."""
    chunks = []
    for ch, prog, notes in tracks:
        ev = []
        for s, d, n, v in notes:
            ev.append((s, 1, bytes([0x90 | ch, n, v])))
            ev.append((s + d, 0, bytes([0x80 | ch, n, 0])))
        ev.sort(key=lambda e: (e[0], e[1]))
        data = b"\x00\xff\x51\x03" + tempo.to_bytes(3, "big")
        if ch != 9:
            data += b"\x00" + bytes([0xC0 | ch, prog])
        t = 0
        for at, _, msg in ev:
            data += vlq(at - t) + msg
            t = at
        data += b"\x00\xff\x2f\x00"
        chunks.append(b"MTrk" + struct.pack(">I", len(data)) + data)
    head = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), tpq)
    with open(path, "wb") as f:
        f.write(head + b"".join(chunks))


def compose(seed, beats=96):
    r = random.Random(seed)
    key = r.choice([0, 2, 5, 7, 9])
    scale = [0, 2, 4, 5, 7, 9, 11]
    prog = [[0, 4, 7], [9, 0, 4], [5, 9, 0], [7, 11, 2]]
    q = 480
    melody, chords, bass, drums = [], [], [], []
    deg = 7
    for b in range(beats):
        bar, beat = divmod(b, 4)
        ch = prog[bar % 4]
        if beat == 0:
            for n in ch:
                chords.append((b * q, 4 * q - 20, 48 + key + n, 70))
            bass.append((b * q, 2 * q - 20, 36 + key + ch[0], 95))
            bass.append(((b + 2) * q, 2 * q - 20, 36 + key + ch[r.choice([0, 2])], 85))
        for sub in range(2 if r.random() < 0.5 else 1):
            deg = max(0, min(14, deg + r.choice([-2, -1, -1, 1, 1, 2, 0])))
            note = 60 + key + 12 * (deg // 7) + scale[deg % 7]
            d = q // 2 if sub or r.random() < 0.5 else q
            melody.append((b * q + sub * q // 2, d - 10, note, r.randint(70, 110)))
        drums.append((b * q, 100, 36 if beat % 2 == 0 else 38, 100))
        drums.append((b * q + q // 2, 60, 42, 70))
    return melody, chords, bass, drums


def render(name, tracks, rate=44100, fmt="s16", gain="0.6"):
    mid = os.path.join(OUT, name + ".mid")
    midi(mid, tracks)
    wav = os.path.join(OUT, name + ".wav")
    run("fluidsynth", "-ni", "-g", gain, "-r", str(rate), "-O", fmt, "-T", "wav", "-F", wav, SF2, mid)
    os.remove(mid)


m, c, b, d = compose(1)
render("piano-44k-16", [(0, 0, m), (1, 0, c)])
m, c, b, d = compose(2)
render("band-44k-16", [(0, 81, m), (1, 4, c), (2, 33, b), (9, 0, d)])
m, c, b, d = compose(3)
render("strings-48k-24", [(0, 40, m), (1, 48, c), (2, 42, b)], rate=48000, fmt="s24")
m, c, b, d = compose(4, beats=48)
render("organ-96k-24", [(0, 19, m), (1, 19, c)], rate=96000, fmt="s24")
m, c, b, d = compose(5, beats=64)
render("guitar-22k-16", [(0, 25, m), (1, 25, c), (2, 32, b)], rate=22050)

text = ("Lossless compression keeps every sample. The decoder rebuilds the signal exactly, "
        "bit for bit, from a prediction and a small residual. ") * 2
sp = os.path.join(OUT, "speech-22k-16.wav")
run("espeak-ng", "-s", "150", "-w", sp, text)
run("ffmpeg", "-y", "-loglevel", "error", "-i", sp, "-ar", "8000", "-c:a", "pcm_u8", os.path.join(OUT, "speech-8k-8.wav"))
run("ffmpeg", "-y", "-loglevel", "error", "-i", sp, "-ar", "11025", os.path.join(OUT, "speech-11k-16.wav"))


def lavfi(name, src, ar=44100, ac=2, fmt="pcm_s16le", extra=()):
    run("ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", src, *extra, "-ar", str(ar), "-ac", str(ac), "-c:a", fmt,
        os.path.join(OUT, name + ".wav"))


lavfi("pink-noise-44k-16", "anoisesrc=d=6:c=pink:a=0.3:r=44100:seed=7")
lavfi("white-noise-48k-24", "anoisesrc=d=4:c=white:a=0.5:r=48000:seed=9", ar=48000, fmt="pcm_s24le")
lavfi("chirp-44k-16", "aevalsrc='0.5*sin(2*PI*(50+2000*t)*t)|0.5*sin(2*PI*(60+1800*t)*t)':d=5:s=44100")
lavfi("chords-37800-16", "aevalsrc='0.2*sin(2*PI*261.6*t)+0.2*sin(2*PI*329.6*t)+0.2*sin(2*PI*392*t)':d=4:s=37800", ar=37800, ac=1)
lavfi("square-88k-24", "aevalsrc='0.3*sgn(sin(2*PI*110*t))':d=2:s=88200", ar=88200, fmt="pcm_s24le")
lavfi("tone-mix-51-48k-16", "sine=f=220:d=4,aformat=channel_layouts=mono", ar=48000, ac=6,
      extra=("-af", "pan=5.1|c0=c0|c1=0.5*c0|c2=0.3*c0|c3=0.1*c0|c4=0.7*c0|c5=0.2*c0"))


def write_wav(name, chans, rate, sampwidth):
    path = os.path.join(OUT, name + ".wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(len(chans))
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(len(chans[0])):
            for c in chans:
                v = c[i]
                if sampwidth == 1:
                    frames += bytes([(v + 128) & 0xFF])
                else:
                    frames += int(v).to_bytes(sampwidth, "little", signed=True)
        w.writeframes(bytes(frames))


r = random.Random(11)
n = 30000
# Mostly silence with a few clicks: constant subframes and odd block tails.
clicks = [0] * n
for k in range(5):
    p = r.randrange(n - 50)
    for j in range(40):
        clicks[p + j] = r.randint(-20000, 20000)
write_wav("clicks-44k-16", [clicks, [0] * n], 44100, 2)
# A 12-bit signal in a 16-bit file: four wasted bits in every sample.
w12 = [max(-2048, min(2047, r.randint(-500, 500) + 1400 * ((i // 300) % 3 - 1))) << 4 for i in range(n)]
write_wav("wasted4-44k-16", [w12, [v // 2 & ~15 for v in w12]], 44100, 2)
# Full scale, both rails, and DC: side channel needs 17 bits.
rails = [32767 if (i // 37) % 2 else -32768 for i in range(n)]
write_wav("rails-44k-16", [rails, [-v - 1 for v in rails]], 44100, 2)
# Identical channels (side is zero) and a DC offset.
same = [int(8000 * ((i * 7 % 101) / 101 - 0.5)) + 3000 for i in range(n)]
write_wav("dual-mono-44k-16", [same, same], 44100, 2)
# Shorter than one block, and one sample.
write_wav("short-44k-16", [same[:1000], same[:1000]], 44100, 2)
write_wav("one-sample-44k-16", [[123]], 44100, 2)
print("corpus written to", OUT)
