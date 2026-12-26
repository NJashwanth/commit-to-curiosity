// Command tsgp propagates two-line element sets with SGP4/SDP4 and
// predicts what an observer on the ground will see.
//
//	tsgp info FILE                     elements, period, perigee and apogee
//	tsgp prop FILE [-sat N] -from -to -step   TEME states (minutes from epoch)
//	tsgp verify [-math go|cr] [-ref tcppver.out] SGP4-VER.TLE
//	tsgp passes FILE -sat N -lat -lon [-alt] [-start] [-days] [-min]
//	tsgp track FILE -sat N [-start] [-minutes] [-step]
package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"tinysgp4/astro"
	"tinysgp4/sgp4"
)

func main() { os.Exit(run(os.Args[1:], os.Stdout, os.Stderr)) }

const usage = `usage: tsgp <command> [flags] FILE
commands:
  info     show each element set: orbit size, period, model, resonance
  prop     print TEME position (km) and velocity (km/s) over a span
  verify   run Vallado's verification file and compare with tcppver.out
  passes   list passes over an observer with rise, peak, set and visibility
  track    print the sub-satellite point over time
`

func run(args []string, out, errw io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(errw, usage)
		return 2
	}
	var err error
	switch args[0] {
	case "info":
		err = cmdInfo(args[1:], out)
	case "prop":
		err = cmdProp(args[1:], out)
	case "verify":
		err = cmdVerify(args[1:], out)
	case "passes":
		err = cmdPasses(args[1:], out)
	case "track":
		err = cmdTrack(args[1:], out)
	case "-h", "help", "--help":
		fmt.Fprint(out, usage)
		return 0
	default:
		fmt.Fprintf(errw, "unknown command %q\n%s", args[0], usage)
		return 2
	}
	if err != nil {
		fmt.Fprintln(errw, "tsgp:", err)
		return 1
	}
	return 0
}

func newFlags(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	return fs
}

// parseArgs lets flags come before or after the file name.
func parseArgs(fs *flag.FlagSet, args []string) ([]string, error) {
	var pos []string
	for len(args) > 0 {
		if err := fs.Parse(args); err != nil {
			return nil, err
		}
		args = fs.Args()
		if len(args) > 0 {
			pos = append(pos, args[0])
			args = args[1:]
		}
	}
	return pos, nil
}

func loadTLEs(path string) ([]*sgp4.TLE, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	tles, err := sgp4.ParseTLEs(string(b))
	if err != nil {
		return nil, err
	}
	if len(tles) == 0 {
		return nil, fmt.Errorf("%s: no element sets", path)
	}
	return tles, nil
}

func pick(tles []*sgp4.TLE, sat string) (*sgp4.TLE, error) {
	if sat == "" {
		if len(tles) == 1 {
			return tles[0], nil
		}
		return nil, fmt.Errorf("the file has %d element sets; choose one with -sat", len(tles))
	}
	for _, t := range tles {
		n, _ := t.SatNumber()
		if strconv.Itoa(n) == strings.TrimLeft(sat, "0") || t.SatNum == sat || strings.EqualFold(t.Name, sat) {
			return t, nil
		}
	}
	return nil, fmt.Errorf("no element set for %q", sat)
}

func cmdInfo(args []string, out io.Writer) error {
	fs := newFlags("info")
	pos, err := parseArgs(fs, args)
	if err != nil || len(pos) != 1 {
		return fmt.Errorf("usage: tsgp info FILE")
	}
	tles, err := loadTLEs(pos[0])
	if err != nil {
		return err
	}
	for _, t := range tles {
		n, _ := t.SatNumber()
		sat, err := sgp4.NewSatellite(t, sgp4.WGS72, 'i')
		jd, fr := t.Epoch()
		name := t.Name
		if name == "" {
			name = "-"
		}
		fmt.Fprintf(out, "%d %s  epoch %s\n", n, name, sgp4.TimeFromJD(jd, fr).Format("2006-01-02 15:04:05.000000 UTC"))
		fmt.Fprintf(out, "  incl %.4f deg  ecc %.7f  %.8f rev/day  bstar %.4e\n", t.Incl, t.Ecc, t.MeanMotion, t.BStar)
		if !t.Checksum1OK || !t.Checksum2OK {
			fmt.Fprintf(out, "  checksum wrong on line %s\n", map[bool]string{true: "2", false: "1"}[t.Checksum1OK])
		}
		if sat == nil || sat.NoUnkozai == 0 {
			fmt.Fprintf(out, "  cannot initialise: %v\n", err)
			continue
		}
		re := sgp4.WGS72.RadiusEarthKm
		period := 2 * math.Pi / sat.NoUnkozai
		model := "SGP4 (near earth)"
		if sat.IsDeepSpace() {
			model = "SDP4 (deep space"
			switch sat.Resonance() {
			case 1:
				model += ", 1-day resonance)"
			case 2:
				model += ", half-day resonance)"
			default:
				model += ")"
			}
		} else if sat.SimplifiedDrag() {
			model += ", simplified drag"
		}
		fmt.Fprintf(out, "  period %.2f min  perigee %.1f km  apogee %.1f km  %s\n",
			period, sat.AltP*re, sat.AltA*re, model)
		if err != nil {
			fmt.Fprintf(out, "  at epoch: %v\n", err)
		}
	}
	return nil
}

func mathFlag(fs *flag.FlagSet) *string {
	return fs.String("math", "go", "elementary functions: go (Go's math) or cr (correctly rounded)")
}

func applyMath(m string) error {
	switch m {
	case "go":
		sgp4.UseMath(sgp4.GoMath)
	case "cr":
		sgp4.UseMath(sgp4.CorrectlyRounded)
	default:
		return fmt.Errorf("-math must be go or cr")
	}
	return nil
}

func cmdProp(args []string, out io.Writer) error {
	fs := newFlags("prop")
	satF := fs.String("sat", "", "catalog number or name")
	from := fs.Float64("from", 0, "start, minutes from epoch")
	to := fs.Float64("to", 1440, "end, minutes from epoch")
	step := fs.Float64("step", 60, "step, minutes")
	grav := fs.String("grav", "wgs72", "gravity model: wgs72, wgs72old, wgs84")
	mf := mathFlag(fs)
	pos, err := parseArgs(fs, args)
	if err != nil || len(pos) != 1 {
		return fmt.Errorf("usage: tsgp prop FILE [-sat N] [-from M] [-to M] [-step M]")
	}
	if err := applyMath(*mf); err != nil {
		return err
	}
	defer sgp4.UseMath(sgp4.GoMath)
	g, ok := sgp4.GravityByName(*grav)
	if !ok {
		return fmt.Errorf("unknown gravity model %q", *grav)
	}
	if *step <= 0 {
		return fmt.Errorf("-step must be positive")
	}
	tles, err := loadTLEs(pos[0])
	if err != nil {
		return err
	}
	t, err := pick(tles, *satF)
	if err != nil {
		return err
	}
	sat, err := sgp4.NewSatellite(t, g, 'i')
	if err != nil {
		return err
	}
	w := bufio.NewWriter(out)
	defer w.Flush()
	for ts := *from; ts <= *to+1e-9; ts += *step {
		r, v, err := sat.Propagate(ts)
		if err != nil {
			fmt.Fprintf(w, "%17.8f %v\n", ts, err)
			return nil
		}
		fmt.Fprintf(w, "%17.8f %16.8f %16.8f %16.8f %14.9f %14.9f %14.9f\n", ts, r[0], r[1], r[2], v[0], v[1], v[2])
	}
	return nil
}

func cmdVerify(args []string, out io.Writer) error {
	fs := newFlags("verify")
	ref := fs.String("ref", "", "tcppver.out to compare with")
	mf := mathFlag(fs)
	pos, err := parseArgs(fs, args)
	if err != nil || len(pos) != 1 {
		return fmt.Errorf("usage: tsgp verify [-math go|cr] [-ref tcppver.out] SGP4-VER.TLE")
	}
	if err := applyMath(*mf); err != nil {
		return err
	}
	defer sgp4.UseMath(sgp4.GoMath)
	b, err := os.ReadFile(pos[0])
	if err != nil {
		return err
	}
	cases, err := sgp4.ParseVerifyFile(string(b))
	if err != nil {
		return err
	}
	var refLines []string
	if *ref != "" {
		rb, err := os.ReadFile(*ref)
		if err != nil {
			return err
		}
		refLines = strings.Split(strings.ReplaceAll(string(rb), "\r", ""), "\n")
	}
	w := bufio.NewWriter(out)
	defer w.Flush()
	li := 0
	states, errs := 0, 0
	worstR, worstV := 0.0, 0.0
	var codes []string
	for _, c := range cases {
		n, _ := c.TLE.SatNumber()
		if refLines != nil {
			for li < len(refLines) && !strings.HasSuffix(strings.TrimSpace(refLines[li]), "xx") {
				li++
			}
			li++
		}
		for _, p := range sgp4.RunVerify(c, sgp4.WGS72, 'i') {
			if p.Err != 0 {
				errs++
				codes = append(codes, strconv.Itoa(p.Err))
				if p.T == 0 && refLines != nil {
					li++
				}
				continue
			}
			states++
			if refLines == nil {
				fmt.Fprintf(w, "%5d %17.8f %16.8f %16.8f %16.8f %14.9f %14.9f %14.9f\n", n, p.T, p.R[0], p.R[1], p.R[2], p.V[0], p.V[1], p.V[2])
				continue
			}
			if li >= len(refLines) {
				return fmt.Errorf("tcppver.out ends early")
			}
			f := strings.Fields(refLines[li])
			li++
			if len(f) < 7 {
				return fmt.Errorf("tcppver.out line %d: too short", li)
			}
			for i := 0; i < 3; i++ {
				rr, _ := strconv.ParseFloat(f[1+i], 64)
				vv, _ := strconv.ParseFloat(f[4+i], 64)
				worstR = math.Max(worstR, math.Abs(rr-p.R[i]))
				worstV = math.Max(worstV, math.Abs(vv-p.V[i]))
			}
		}
	}
	fmt.Fprintf(w, "%d cases, %d states, %d ended in errors (codes %s)\n", len(cases), states, errs, strings.Join(codes, " "))
	if refLines != nil {
		fmt.Fprintf(w, "worst difference from tcppver.out: position %.3g km, velocity %.3g km/s\n", worstR, worstV)
	}
	return nil
}

func parseStart(s string, sat *sgp4.Satellite) (float64, error) {
	if s == "" || s == "epoch" {
		return 0, nil
	}
	tm, err := time.Parse(time.RFC3339, s)
	if err != nil {
		return 0, fmt.Errorf("-start: want RFC 3339 like 2026-12-26T00:00:00Z or 'epoch'")
	}
	jd, fr := sgp4.JDFromTime(tm)
	return (jd-sat.JDEpoch)*1440 + (fr-sat.JDEpochF)*1440, nil
}

func deg(r float64) float64 { return r * 180 / math.Pi }

func compass(az float64) string {
	names := []string{"N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"}
	return names[int(math.Floor(deg(az)/22.5+0.5))%16]
}

func cmdPasses(args []string, out io.Writer) error {
	fs := newFlags("passes")
	satF := fs.String("sat", "", "catalog number or name")
	lat := fs.Float64("lat", math.NaN(), "observer latitude, degrees north")
	lon := fs.Float64("lon", math.NaN(), "observer longitude, degrees east")
	alt := fs.Float64("alt", 0, "observer height, metres")
	start := fs.String("start", "", "start time (RFC 3339) or epoch")
	days := fs.Float64("days", 3, "how many days to search")
	minEl := fs.Float64("min", 10, "minimum elevation, degrees")
	dut1 := fs.Float64("dut1", 0, "UT1-UTC in seconds")
	visible := fs.Bool("visible", false, "only passes that can be seen with the naked eye")
	pos, err := parseArgs(fs, args)
	if err != nil || len(pos) != 1 || math.IsNaN(*lat) || math.IsNaN(*lon) {
		return fmt.Errorf("usage: tsgp passes FILE -sat N -lat DEG -lon DEG [-alt M] [-start T] [-days D] [-min DEG]")
	}
	tles, err := loadTLEs(pos[0])
	if err != nil {
		return err
	}
	t, err := pick(tles, *satF)
	if err != nil {
		return err
	}
	sat, err := sgp4.NewSatellite(t, sgp4.WGS72, 'i')
	if err != nil {
		return err
	}
	t0, err := parseStart(*start, sat)
	if err != nil {
		return err
	}
	obs := astro.Observer{Where: astro.Deg(*lat, *lon, *alt), DUT1: *dut1}
	step := math.Min(1, 2*math.Pi/sat.NoUnkozai/100)
	if step < 0.05 {
		step = 0.05
	}
	passes := astro.FindPasses(sat, obs, t0, t0+*days*1440, step, *minEl*math.Pi/180)
	w := bufio.NewWriter(out)
	defer w.Flush()
	stamp := func(s astro.Sky) string {
		return sgp4.TimeFromJD(s.JD, s.Frc).Format("2006-01-02 15:04:05")
	}
	shown := 0
	for _, p := range passes {
		if *visible && !p.Visible {
			continue
		}
		shown++
		vis := "not visible"
		if p.Visible {
			vis = fmt.Sprintf("visible %.1f min", p.VisibleMinutes)
		}
		fmt.Fprintf(w, "rise %s UTC az %3.0f %-3s | peak %s el %4.1f az %3.0f %-3s range %6.0f km | set %s az %3.0f %-3s | %s, %s at peak\n",
			stamp(p.Rise), deg(p.Rise.Look.Az), compass(p.Rise.Look.Az),
			stamp(p.Culmination)[11:], deg(p.Culmination.Look.El), deg(p.Culmination.Look.Az), compass(p.Culmination.Look.Az), p.Culmination.Look.Range,
			stamp(p.Set)[11:], deg(p.Set.Look.Az), compass(p.Set.Look.Az), vis, p.Culmination.Light)
	}
	fmt.Fprintf(w, "%d passes above %.0f deg in %.1f days\n", shown, *minEl, *days)
	return nil
}

func cmdTrack(args []string, out io.Writer) error {
	fs := newFlags("track")
	satF := fs.String("sat", "", "catalog number or name")
	start := fs.String("start", "", "start time (RFC 3339) or epoch")
	minutes := fs.Float64("minutes", 100, "how long")
	step := fs.Float64("step", 5, "step, minutes")
	pos, err := parseArgs(fs, args)
	if err != nil || len(pos) != 1 {
		return fmt.Errorf("usage: tsgp track FILE -sat N [-start T] [-minutes M] [-step M]")
	}
	if *step <= 0 {
		return fmt.Errorf("-step must be positive")
	}
	tles, err := loadTLEs(pos[0])
	if err != nil {
		return err
	}
	t, err := pick(tles, *satF)
	if err != nil {
		return err
	}
	sat, err := sgp4.NewSatellite(t, sgp4.WGS72, 'i')
	if err != nil {
		return err
	}
	t0, err := parseStart(*start, sat)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(out)
	defer w.Flush()
	for ts := t0; ts <= t0+*minutes+1e-9; ts += *step {
		s := astro.SkyAt(sat, astro.Observer{}, ts)
		if s.Err != nil {
			fmt.Fprintf(w, "%v\n", s.Err)
			return nil
		}
		fmt.Fprintf(w, "%s  lat %8.3f  lon %9.3f  height %8.1f km  %s\n",
			sgp4.TimeFromJD(s.JD, s.Frc).Format("2006-01-02 15:04:05"), deg(s.Sub.Lat), deg(s.Sub.Lon), s.Sub.Alt, s.Light)
	}
	return nil
}
