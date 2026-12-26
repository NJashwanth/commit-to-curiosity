package main

import (
	"bytes"
	"strings"
	"testing"
)

func runCmd(args ...string) (int, string, string) {
	var out, errw bytes.Buffer
	code := run(args, &out, &errw)
	return code, out.String(), errw.String()
}

func TestVerifyCommand(t *testing.T) {
	for _, m := range []string{"go", "cr"} {
		code, out, errs := runCmd("verify", "-math", m, "-ref", "../../testdata/tcppver.out", "../../testdata/SGP4-VER.TLE")
		if code != 0 {
			t.Fatalf("%d %s", code, errs)
		}
		if !strings.Contains(out, "33 cases, 666 states, 7 ended in errors (codes 1 1 6 6 4 3 6)") ||
			!strings.Contains(out, "position 1.1") {
			t.Fatalf("%s", out)
		}
	}
	code, out, _ := runCmd("verify", "../../testdata/SGP4-VER.TLE")
	if code != 0 || strings.Count(out, "\n") != 667 {
		t.Fatalf("%d lines", strings.Count(out, "\n"))
	}
}

func TestInfoPropTrack(t *testing.T) {
	code, out, _ := runCmd("info", "../../testdata/SGP4-VER.TLE")
	for _, want := range []string{"half-day resonance", "1-day resonance", "simplified drag", "SGP4 (near earth)", "checksum wrong", "at epoch: sgp4 error"} {
		if !strings.Contains(out, want) {
			t.Errorf("info lacks %q", want)
		}
	}
	if code != 0 {
		t.Fatal(code)
	}
	code, out, _ = runCmd("prop", "../../testdata/SGP4-VER.TLE", "-sat", "5", "-from", "0", "-to", "360", "-step", "360")
	if code != 0 || !strings.Contains(out, "7022.46529") || !strings.Contains(out, "-7154.03120") {
		t.Fatalf("prop: %s", out)
	}
	code, out, _ = runCmd("prop", "../../demo/demosats.tle", "-sat", "DEMOSAT-1 (made-up elements, ISS-like orbit)", "-to", "0", "-grav", "wgs84", "-math", "cr")
	if code != 0 || strings.Count(out, "\n") != 1 {
		t.Fatalf("prop by name: %s", out)
	}
	code, out, _ = runCmd("prop", "../../testdata/SGP4-VER.TLE", "-sat", "28350", "-to", "1e5", "-step", "5000")
	if code != 0 || !strings.Contains(out, "sgp4 error 1") {
		t.Fatalf("decay: %s", out)
	}
	code, out, _ = runCmd("track", "../../demo/demosats.tle", "-sat", "99903", "-minutes", "60", "-step", "30")
	if code != 0 || strings.Count(out, "\n") != 3 || !strings.Contains(out, "lon   -80.0") {
		t.Fatalf("track: %s", out)
	}
	code, out, _ = runCmd("track", "../../testdata/SGP4-VER.TLE", "-sat", "28350", "-start", "2006-09-01T00:00:00Z", "-minutes", "10")
	if code != 0 || !strings.Contains(out, "sgp4 error") {
		t.Fatalf("track decay: %s", out)
	}
}

func TestPassesCommand(t *testing.T) {
	code, out, errs := runCmd("passes", "../../demo/demosats.tle", "-sat", "99901", "-lat", "51.4769", "-lon", "-0.0005",
		"-alt", "46", "-start", "2026-12-26T12:00:00Z", "-days", "2")
	if code != 0 {
		t.Fatal(errs)
	}
	if !strings.Contains(out, "10 passes above 10 deg in 2.0 days") || !strings.Contains(out, "visible") {
		t.Fatalf("%s", out)
	}
	code, out, _ = runCmd("passes", "../../demo/demosats.tle", "-sat", "99901", "-lat", "51.4769", "-lon", "-0.0005", "-days", "2", "-visible")
	if code != 0 || strings.Contains(out, "not visible") || !strings.Contains(out, "4 passes") {
		t.Fatalf("visible only: %s", out)
	}
	code, out, _ = runCmd("passes", "../../demo/demosats.tle", "-sat", "99904", "-lat", "51.4769", "-lon", "-0.0005", "-days", "1")
	if code != 0 || !strings.Contains(out, "passes above") {
		t.Fatalf("molniya: %s", out)
	}
}

func TestErrors(t *testing.T) {
	cases := [][]string{
		{},
		{"nope"},
		{"info"},
		{"info", "missing.tle"},
		{"prop", "../../demo/demosats.tle"},
		{"prop", "../../demo/demosats.tle", "-sat", "12345"},
		{"prop", "../../demo/demosats.tle", "-sat", "99901", "-step", "0"},
		{"prop", "../../demo/demosats.tle", "-sat", "99901", "-grav", "egm96"},
		{"prop", "../../demo/demosats.tle", "-sat", "99901", "-math", "fast"},
		{"prop", "../../demo/demosats.tle", "-bogus"},
		{"verify"},
		{"verify", "missing"},
		{"verify", "-ref", "missing", "../../testdata/SGP4-VER.TLE"},
		{"passes", "../../demo/demosats.tle", "-sat", "99901"},
		{"passes", "../../demo/demosats.tle", "-sat", "99901", "-lat", "1", "-lon", "2", "-start", "yesterday"},
		{"track", "../../demo/demosats.tle", "-sat", "99901", "-step", "-1"},
		{"track", "../../go.mod", "-sat", "1"},
	}
	for _, c := range cases {
		if code, _, _ := runCmd(c...); code == 0 {
			t.Errorf("%v should fail", c)
		}
	}
	if code, out, _ := runCmd("help"); code != 0 || !strings.Contains(out, "commands:") {
		t.Error("help")
	}
	if compass(0) != "N" || compass(6.2) != "N" || compass(3.14159) != "S" {
		t.Error("compass")
	}
}
