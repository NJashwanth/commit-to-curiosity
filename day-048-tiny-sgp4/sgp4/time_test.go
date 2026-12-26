package sgp4

import (
	"math"
	"testing"
	"time"
)

func TestJDay(t *testing.T) {
	jd, fr := JDay(2000, 1, 1, 12, 0, 0)
	if jd+fr != 2451545.0 {
		t.Fatalf("J2000 is %v + %v", jd, fr)
	}
	// Vallado example 3-4: 1996 Oct 26 14:20:00 is JD 2450383.09722222
	jd, fr = JDay(1996, 10, 26, 14, 20, 0)
	if math.Abs(jd+fr-2450383.09722222) > 1e-8 {
		t.Fatalf("got %.8f", jd+fr)
	}
	// seconds beyond a day roll into the whole part
	jd, fr = JDay(2000, 1, 1, 0, 0, 86400*1.5)
	if jd != 2451545.5 || fr != 0.5 {
		t.Fatalf("rollover: %v %v", jd, fr)
	}
}

func TestDaysAndInverse(t *testing.T) {
	mon, day, hr, mi, sec := Days2MDHMS(2000, 60.5) // leap year: Feb 29 noon
	if mon != 2 || day != 29 || hr != 12 || mi != 0 || sec != 0 {
		t.Fatalf("%d %d %d %d %v", mon, day, hr, mi, sec)
	}
	mon, day, _, _, _ = Days2MDHMS(2001, 60.5)
	if mon != 3 || day != 1 {
		t.Fatalf("non-leap %d %d", mon, day)
	}
	for _, c := range []struct{ y, m, d, h, mi int }{{1957, 10, 4, 19, 28}, {2026, 12, 26, 13, 10}, {2024, 2, 29, 0, 0}, {1999, 12, 31, 23, 59}} {
		jd, fr := JDay(c.y, c.m, c.d, c.h, c.mi, 30.25)
		y, m, d, h, mi, s := InvJDay(jd, fr)
		if y != c.y || m != c.m || d != c.d || h != c.h || mi != c.mi || math.Abs(s-30.25) > 1e-4 {
			t.Errorf("%v -> %d-%d-%d %d:%d:%v", c, y, m, d, h, mi, s)
		}
	}
	// a fraction of one or more is normalised first
	y, m, d, _, _, _ := InvJDay(2451544.5, 1.25)
	if y != 2000 || m != 1 || d != 2 {
		t.Fatalf("%d %d %d", y, m, d)
	}
	// a whole part not ending in .5 is moved into the fraction
	y, m, d, h, _, _ := InvJDay(2451545.0, 0)
	if y != 2000 || m != 1 || d != 1 || h != 12 {
		t.Fatalf("%d %d %d %d", y, m, d, h)
	}
	// the first instant of a year
	y, m, d, h, _, _ = InvJDay(2451544.5, 0)
	if y != 2000 || m != 1 || d != 1 || h != 0 {
		t.Fatalf("new year: %d %d %d %d", y, m, d, h)
	}
}

func TestGSTime(t *testing.T) {
	// Vallado example 3-5: 1992 Aug 20 12:14 UT1 gives GMST 152.578788 deg
	jd, fr := JDay(1992, 8, 20, 12, 14, 0)
	g := GSTime(jd+fr) / deg2rad
	if math.Abs(g-152.578787886) > 1e-6 {
		t.Fatalf("GMST %.9f", g)
	}
	if g := GSTime(2451545.0 - 36525*3); g < 0 || g >= twoPi {
		t.Fatalf("out of range %v", g)
	}
}

func TestGoTimeConversion(t *testing.T) {
	tm := time.Date(2026, 12, 26, 13, 10, 35, 123456000, time.UTC)
	jd, fr := JDFromTime(tm)
	back := TimeFromJD(jd, fr)
	if !back.Equal(tm) {
		t.Fatalf("%v != %v", back, tm)
	}
	if TimeFromJD(2451545.0, 0) != time.Date(2000, 1, 1, 12, 0, 0, 0, time.UTC) {
		t.Fatal("J2000 noon")
	}
	if !TimeFromJD(2451544.5, 1.5).Equal(time.Date(2000, 1, 2, 12, 0, 0, 0, time.UTC)) {
		t.Fatal("fraction above one")
	}
}

func TestGravity(t *testing.T) {
	for _, n := range []string{"wgs72old", "wgs72", "wgs84"} {
		g, ok := GravityByName(n)
		if !ok || g.Name != n || math.Abs(g.Xke-0.0743669161) > 1e-6 || g.TuMin*g.Xke != 1 {
			t.Errorf("%s: %+v", n, g)
		}
	}
	if _, ok := GravityByName("egm96"); ok {
		t.Error("unknown model")
	}
}
