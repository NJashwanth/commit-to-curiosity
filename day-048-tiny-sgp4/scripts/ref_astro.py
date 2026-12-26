"""Reference values for the astro package from Skyfield 1.x (sub-satellite
point and look angles of SGP4 satellites, with its built-in UT1) and
astropy/ERFA (the Sun in the true equator and equinox of date).

Usage: python scripts/ref_astro.py > testdata/ref_astro.txt
Lines:
  look satnum jd_utc frac_utc dut1 lat lon elev_m alt az dist_km range_rate
  sun jd_utc frac_utc x y z   (unit vector, true of date)
"""
import random
from datetime import datetime, timedelta, timezone

import astropy.units as u
from astropy.coordinates import TETE, get_sun
from astropy.time import Time
from skyfield.api import EarthSatellite, load, wgs84

ts = load.timescale(builtin=True)
rng = random.Random(48)
tles = [
    # verification set: near earth, deep space, low inclination
    ("1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
     "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774"),
    ("1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
     "2 28057  98.7056 247.0779 0011229  94.5604 265.6983 14.27377345141405"),
    ("1 23599U 95029B   06171.76535463  .00085586  12891-6  12956-2 0  2905",
     "2 23599   6.9327   0.2849 5782022 274.4436  25.2425  4.47796565123555"),
    ("1 21897U 92011A   06176.02341244 -.00001273  00000-0 -13525-3 0  3044",
     "2 21897  62.1749 198.0096 7421690 253.0462  20.1561  2.01269994104880"),
]
obs = wgs84.latlon(51.4769, -0.0005, elevation_m=46.0)
for l1, l2 in tles:
    sat = EarthSatellite(l1, l2, ts=ts)
    jd0 = sat.model.jdsatepoch + sat.model.jdsatepochF
    for k in range(25):
        jd = jd0 + rng.random() * 3 - 1
        whole = int(jd - 0.5) + 0.5
        frac = round((jd - whole) * 86400) / 86400
        # through the calendar, so leap seconds do not shift the instant
        when = datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=whole - 2451545.0 + frac)
        t = ts.from_datetime(when)
        g = sat.at(t)
        sp = wgs84.subpoint_of(g)
        el = wgs84.height_of(g)
        alt, az, dist, _, _, rr = (sat - obs).at(t).frame_latlon_and_rates(obs)
        print("look", sat.model.satnum, repr(float(whole)), repr(float(frac)), repr(float(t.dut1)),
              repr(float(sp.latitude.degrees)), repr(float(sp.longitude.degrees)), repr(float(el.m)),
              repr(float(alt.degrees)), repr(float(az.degrees)), repr(float(dist.km)), repr(float(rr.km_per_s)))
for k in range(40):
    whole = 2433282.5 + rng.randrange(0, 36500)
    frac = rng.random()
    t = Time(whole, frac, format="jd", scale="utc")
    s = get_sun(t).transform_to(TETE(obstime=t)).cartesian.xyz.to(u.km).value
    n = sum(x * x for x in s) ** 0.5
    print("sun", repr(float(whole)), repr(float(frac)), *(repr(float(x / n)) for x in s))
