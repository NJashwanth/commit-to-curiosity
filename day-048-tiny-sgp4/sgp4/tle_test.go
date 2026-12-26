package sgp4

import (
	"encoding/json"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

type refFields struct {
	Line1, Line2 string
	Epochyr      string
	Epochdays    string
	Jdsatepoch   string
	Ndot, Nddot  string
	Bstar        string
	Inclo, Nodeo string
	Ecco, Argpo  string
	Mo           string
	NoKozai      string `json:"no_kozai"`
	Gsto         string
}

func loadRefFields(t *testing.T) []refFields {
	t.Helper()
	b, err := os.ReadFile("../testdata/ref_fields.json")
	if err != nil {
		t.Fatal(err)
	}
	var out []refFields
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func f64(t *testing.T, s string) float64 {
	t.Helper()
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// Every field the reference code derives from the verification element
// sets comes out bit for bit the same.
func TestParseMatchesReference(t *testing.T) {
	refs := loadRefFields(t)
	if len(refs) != 33 {
		t.Fatalf("want 33 element sets, got %d", len(refs))
	}
	for _, r := range refs {
		tle, err := ParseTLE(r.Line1, r.Line2)
		if err != nil {
			t.Fatalf("%s: %v", r.Line1[:8], err)
		}
		check := func(name string, got float64, want string) {
			if w := f64(t, want); got != w {
				t.Errorf("%s %s: got %v want %v", tle.SatNum, name, got, w)
			}
		}
		check("epochdays", tle.EpochDays, r.Epochdays)
		check("ndot", tle.NDot/(xpdotp*1440.0), r.Ndot)
		check("nddot", tle.NDDot/(xpdotp*1440.0*1440), r.Nddot)
		check("bstar", tle.BStar, r.Bstar)
		check("inclo", tle.Incl*deg2rad, r.Inclo)
		check("nodeo", tle.RAAN*deg2rad, r.Nodeo)
		check("ecco", tle.Ecc, r.Ecco)
		check("argpo", tle.ArgP*deg2rad, r.Argpo)
		check("mo", tle.MeanAnomaly*deg2rad, r.Mo)
		check("no_kozai", tle.MeanMotion/xpdotp, r.NoKozai)
		jd, frac := tle.Epoch()
		check("jdsatepoch", jd, r.Jdsatepoch)
		check("gsto", GSTime((jd+frac-2433281.5)+2433281.5), r.Gsto)
	}
}

func TestChecksumAndAlpha5(t *testing.T) {
	l1 := "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
	l2 := "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
	tle, err := ParseTLE(l1, l2)
	if err != nil {
		t.Fatal(err)
	}
	if !tle.Checksum1OK || !tle.Checksum2OK {
		t.Fatal("ISS checksums should be valid")
	}
	if tle.BStar != -0.11606e-4 || tle.NDot != -0.00002182 || tle.Incl != 51.6416 {
		t.Fatalf("fields: %+v", tle)
	}
	if n, _ := tle.SatNumber(); n != 25544 {
		t.Fatalf("satnum %d", n)
	}
	bad := l1[:68] + "0"
	if tle, _ := ParseTLE(bad, l2); tle.Checksum1OK {
		t.Fatal("changed checksum digit should fail")
	}
	for _, c := range []struct {
		s string
		n int
	}{{"00005", 5}, {"A0000", 100000}, {"H9999", 179999}, {"J0000", 180000}, {"P1234", 231234}, {"Z9999", 339999}} {
		n, err := DecodeAlpha5(c.s)
		if err != nil || n != c.n {
			t.Errorf("%s: %d %v", c.s, n, err)
		}
		s, _ := EncodeAlpha5(c.n)
		if s != c.s {
			t.Errorf("encode %d: %s", c.n, s)
		}
	}
	for _, s := range []string{"I0000", "O1234", "A12", "x1234", ""} {
		if _, err := DecodeAlpha5(s); err == nil {
			t.Errorf("%q should fail", s)
		}
	}
	if _, err := EncodeAlpha5(340000); err == nil {
		t.Error("340000 should not encode")
	}
}

func TestParseErrors(t *testing.T) {
	l1 := "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
	l2 := "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
	cases := [][2]string{
		{"", l2},
		{l1, "3" + l2[1:]},
		{l1, strings.Replace(l2, "25544", "25545", 1)},
		{l1[:18] + "xx" + l1[20:], l2},
		{l1[:20] + "abc" + l1[23:], l2},
		{l1[:53] + "x" + l1[54:], l2},
		{l1, l2[:9] + "x" + l2[10:]},
		{l1[:44] + "*" + l1[45:], l2},
	}
	for i, c := range cases {
		if _, err := ParseTLE(c[0], c[1]); err == nil {
			t.Errorf("case %d should fail", i)
		}
	}
}

func TestFormatRoundTrip(t *testing.T) {
	text, err := os.ReadFile("../testdata/SGP4-VER.TLE")
	if err != nil {
		t.Fatal(err)
	}
	tles, err := ParseTLEs(string(text))
	if err != nil {
		t.Fatal(err)
	}
	if len(tles) != 33 {
		t.Fatalf("got %d element sets", len(tles))
	}
	for _, a := range tles {
		l1, l2 := FormatTLE(a)
		b, err := ParseTLE(l1, l2)
		if err != nil {
			t.Fatalf("%s: %v\n%s\n%s", a.SatNum, err, l1, l2)
		}
		if !b.Checksum1OK || !b.Checksum2OK {
			t.Errorf("%s: bad checksum after format", a.SatNum)
		}
		for _, p := range [][2]float64{{a.EpochDays, b.EpochDays}, {a.NDot, b.NDot}, {a.Incl, b.Incl},
			{a.RAAN, b.RAAN}, {a.Ecc, b.Ecc}, {a.ArgP, b.ArgP}, {a.MeanAnomaly, b.MeanAnomaly}, {a.MeanMotion, b.MeanMotion}} {
			if p[0] != p[1] {
				t.Errorf("%s: %v became %v\n%s\n%s", a.SatNum, p[0], p[1], l1, l2)
			}
		}
		for _, p := range [][2]float64{{a.BStar, b.BStar}, {a.NDDot, b.NDDot}} {
			if math.Abs(p[0]-p[1]) > 1e-15*math.Max(1, math.Abs(p[0])) {
				t.Errorf("%s: %v became %v", a.SatNum, p[0], p[1])
			}
		}
	}
}
