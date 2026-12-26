package astro

import (
	"math"
	"testing"

	"tinysgp4/sgp4"
)

func init() {
	refTLEs["25544"] = [2]string{"1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927",
		"2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"}
}

func mustSat(t *testing.T, num string) *sgp4.Satellite {
	tle, err := sgp4.ParseTLE(refTLEs[num][0], refTLEs[num][1])
	if err != nil {
		t.Fatal(err)
	}
	sat, err := sgp4.NewSatellite(tle, sgp4.WGS72, 'i')
	if err != nil {
		t.Fatal(err)
	}
	return sat
}

// Rise, culmination and set times agree with Skyfield's find_events to
// within the half second it refines them to.
func TestPassesAgainstSkyfield(t *testing.T) {
	refs := map[string][][3]float64{}
	var dut1 = map[string]float64{}
	for _, f := range readPasses(t) {
		refs[f.sat] = append(refs[f.sat], [3]float64{f.event, f.jd, f.frac})
		dut1[f.sat] = f.dut1
	}
	worst := map[int]float64{}
	total := 0
	for num, evs := range refs {
		sat := mustSat(t, num)
		obs := Observer{Where: Deg(51.4769, -0.0005, 46), DUT1: dut1[num]}
		passes := FindPasses(sat, obs, 0, 3*1440, 1, 10*d2r)
		var mine [][2]float64
		for _, p := range passes {
			mine = append(mine, [2]float64{0, p.Rise.T}, [2]float64{1, p.Culmination.T}, [2]float64{2, p.Set.T})
		}
		if len(mine) != len(evs) {
			t.Fatalf("%s: %d events, Skyfield %d", num, len(mine), len(evs))
		}
		for i, e := range evs {
			tref := (e[1]-sat.JDEpoch)*1440 + (e[2]-sat.JDEpochF)*1440
			if int(e[0]) != int(mine[i][0]) {
				t.Fatalf("%s: event %d kind %v vs %v", num, i, mine[i][0], e[0])
			}
			d := math.Abs(mine[i][1]-tref) * 60
			worst[int(e[0])] = math.Max(worst[int(e[0])], d)
			total++
		}
	}
	t.Logf("%d events; worst difference rise %.3g s, culmination %.3g s, set %.3g s", total, worst[0], worst[1], worst[2])
	// Skyfield refines its events to half a second (its altitude at its
	// own rise and set times is up to 0.023 deg away from 10); these are refined to a microsecond
	if total != 138 || worst[0] > 0.5 || worst[2] > 0.5 || worst[1] > 0.5 {
		t.Error("too far from Skyfield")
	}
}

type passRow struct {
	sat                   string
	event, jd, frac, dut1 float64
}

func readPasses(t *testing.T) []passRow {
	var out []passRow
	for _, f := range readRefFile(t, "../testdata/ref_passes.txt") {
		out = append(out, passRow{f[0], num(f[1]), num(f[2]), num(f[3]), num(f[4])})
	}
	return out
}

// A pass that is already under way at the start, and one still going at
// the end, are cut at the window.
func TestPassesClippedAndVisible(t *testing.T) {
	sat := mustSat(t, "25544")
	obs := Observer{Where: Deg(51.4769, -0.0005, 46)}
	all := FindPasses(sat, obs, 0, 1440, 1, 0)
	if len(all) < 4 {
		t.Fatalf("%d passes in a day", len(all))
	}
	p := all[1]
	mid := (p.Rise.T + p.Set.T) / 2
	cut := FindPasses(sat, obs, mid, p.Set.T+60, 1, 0)
	if len(cut) == 0 || cut[0].Rise.T != mid {
		t.Fatalf("clipped start: %+v", cut)
	}
	cut = FindPasses(sat, obs, p.Rise.T-30, mid, 1, 0)
	if len(cut) != 1 || cut[0].Set.T != mid {
		t.Fatalf("clipped end: %d", len(cut))
	}
	vis := 0
	for _, p := range FindPasses(sat, obs, 0, 10*1440, 1, 10*d2r) {
		if p.Visible {
			vis++
			if p.VisibleFrom < p.Rise.T || p.VisibleTo > p.Set.T || p.VisibleTo < p.VisibleFrom {
				t.Fatalf("visible window %v..%v outside %v..%v", p.VisibleFrom, p.VisibleTo, p.Rise.T, p.Set.T)
			}
		}
		if p.Culmination.Look.El < 10*d2r || p.Rise.Look.El > 10.001*d2r {
			t.Fatalf("elevations %v %v", p.Rise.Look.El, p.Culmination.Look.El)
		}
	}
	t.Logf("%d visible passes in 10 days", vis)
	if vis == 0 {
		t.Fatal("no visible pass in 10 days")
	}
}

func TestSkyAtError(t *testing.T) {
	refTLEs["28350"] = [2]string{"1 28350U 04020A   06167.21788666  .16154492  76267-5  18678-3 0  8894",
		"2 28350  64.9977 345.6130 0024870 260.7578  99.9590 16.47856722116490"}
	sat := mustSat(t, "28350")
	s := SkyAt(sat, Observer{}, 1e5)
	if s.Err == nil {
		t.Fatal("the orbit should have decayed")
	}
	if FindPasses(sat, Observer{}, 1e5, 1e5+100, 1, 0) != nil {
		t.Fatal("no passes after decay")
	}
}
