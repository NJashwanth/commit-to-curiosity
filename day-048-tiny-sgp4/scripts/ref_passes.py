"""Pass times from Skyfield's find_events for the passes tests: rise above,
culmination and set below 10 degrees at Greenwich over three days.

Usage: python scripts/ref_passes.py > testdata/ref_passes.txt
Lines: satnum event(0 rise, 1 culminate, 2 set) jd_whole utc_fraction dut1
"""
from skyfield.api import EarthSatellite, load, wgs84

ts = load.timescale(builtin=True)
tles = [
    ("1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927",
     "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"),
    ("1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
     "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774"),
    ("1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
     "2 28057  98.7056 247.0779 0011229  94.5604 265.6983 14.27377345141405"),
]
obs = wgs84.latlon(51.4769, -0.0005, elevation_m=46.0)
for l1, l2 in tles:
    sat = EarthSatellite(l1, l2, ts=ts)
    t0 = ts.ut1_jd(sat.model.jdsatepoch + sat.model.jdsatepochF)
    t1 = ts.ut1_jd(t0.ut1 + 3)
    times, events = sat.find_events(obs, t0, t1, altitude_degrees=10.0)
    for t, e in zip(times, events):
        frac = t.tai_fraction - t._leap_seconds() / 86400
        print(sat.model.satnum, e, repr(float(t.whole)), repr(float(frac)), repr(float(t.dut1)))
