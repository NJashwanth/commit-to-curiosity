import random

import pytest

from tjpeg.bitio import BitReader, BitWriter, extend, split_entropy_data


def test_writer_packs_msb_first_and_pads_with_ones():
    w = BitWriter()
    w.write(0b101, 3)
    w.flush()
    assert bytes(w.out) == bytes([0b10111111])


def test_writer_stuffs_zero_after_ff():
    w = BitWriter()
    w.write(0xFF, 8)
    w.write(0x12, 8)
    assert bytes(w.out) == b"\xff\x00\x12"


def test_flush_padding_can_create_ff_and_is_stuffed():
    w = BitWriter()
    w.write(0b1111, 4)
    w.flush()
    assert bytes(w.out) == b"\xff\x00"


def test_zero_size_write_is_a_no_op():
    w = BitWriter()
    w.write(123, 0)
    w.flush()
    assert bytes(w.out) == b""


def test_marker_flushes_first():
    w = BitWriter()
    w.write(0, 1)
    w.marker(0xD3)
    assert bytes(w.out) == b"\x7f\xff\xd3"


def test_round_trip_random_fields():
    rnd = random.Random(5)
    fields = [(rnd.getrandbits(s), s) for s in (rnd.randint(1, 16) for _ in range(2000))]
    w = BitWriter()
    for v, s in fields:
        w.write(v, s)
    w.flush()
    segments, end = split_entropy_data(bytes(w.out) + b"\xff\xd9", 0)
    assert len(segments) == 1 and end == len(w.out)
    r = BitReader(segments[0])
    assert [r.read(s) for _, s in fields] == [v for v, _ in fields]
    assert not r.exhausted


def test_reader_returns_zeros_past_the_end():
    r = BitReader(b"\x80")
    assert r.read(1) == 1
    assert r.read(16) == 0
    assert r.exhausted
    r.skip(100)
    assert r.peek16() == 0
    assert r.read(0) == 0


def test_split_on_restart_markers_and_fill_bytes():
    data = b"\x12\xff\x00\x34\xff\xd0\x56\xff\xff\xd1\x78\xff\xff\xd9"
    segments, end = split_entropy_data(data, 0)
    assert segments == [b"\x12\xff\x34", b"\x56", b"\x78"]
    assert data[end:end + 2] == b"\xff\xd9"


def test_split_without_terminating_marker():
    segments, end = split_entropy_data(b"\x01\x02", 0)
    assert segments == [b"\x01\x02"] and end == 2
    segments, end = split_entropy_data(b"\x01\xff", 0)
    assert end == 2


@pytest.mark.parametrize(
    "bits,size,value", [(0, 0, 0), (0, 1, -1), (1, 1, 1), (0b00, 2, -3), (0b11, 2, 3), (0b0111, 4, -8)]
)
def test_extend(bits, size, value):
    assert extend(bits, size) == value
