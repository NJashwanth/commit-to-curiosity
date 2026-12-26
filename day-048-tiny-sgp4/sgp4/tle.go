package sgp4

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// TLE is a parsed two-line element set, with every field as the lines
// give it (angles in degrees, mean motion in revolutions per day).
type TLE struct {
	Name           string
	SatNum         string // five characters, possibly Alpha-5 like "A0001"
	Classification byte
	IntlDesg       string
	EpochYear      int     // full year
	EpochDays      float64 // day of year, 1.0 is January 1 at 0h UTC
	NDot           float64 // rev/day^2 divided by 2, as printed
	NDDot          float64 // rev/day^3 divided by 6
	BStar          float64 // 1/earth radii
	EphType        int
	ElNum          int
	Incl           float64 // degrees
	RAAN           float64 // degrees
	Ecc            float64
	ArgP           float64 // degrees
	MeanAnomaly    float64 // degrees
	MeanMotion     float64 // rev/day
	RevNum         int
	Line1, Line2   string
	Checksum1OK    bool
	Checksum2OK    bool
}

// SatNumber decodes the catalog number, including Alpha-5 numbers where a
// letter stands for the leading digits (A=10 ... Z=33, skipping I and O).
func (t *TLE) SatNumber() (int, error) {
	return DecodeAlpha5(t.SatNum)
}

// DecodeAlpha5 turns a five-character catalog field into a number.
func DecodeAlpha5(s string) (int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, fmt.Errorf("empty catalog number")
	}
	c := s[0]
	if c >= 'A' && c <= 'Z' {
		if c == 'I' || c == 'O' {
			return 0, fmt.Errorf("alpha-5 letter %c is not used", c)
		}
		v := int(c-'A') + 10
		if c > 'I' {
			v--
		}
		if c > 'O' {
			v--
		}
		rest, err := strconv.Atoi(s[1:])
		if err != nil || len(s) != 5 {
			return 0, fmt.Errorf("bad alpha-5 number %q", s)
		}
		return v*10000 + rest, nil
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0, fmt.Errorf("bad catalog number %q", s)
	}
	return n, nil
}

// EncodeAlpha5 is the inverse of DecodeAlpha5 for 0..339999.
func EncodeAlpha5(n int) (string, error) {
	if n < 0 || n > 339999 {
		return "", fmt.Errorf("catalog number %d out of range", n)
	}
	if n < 100000 {
		return fmt.Sprintf("%05d", n), nil
	}
	lead := n / 10000
	letters := "ABCDEFGHJKLMNPQRSTUVWXYZ"
	return fmt.Sprintf("%c%04d", letters[lead-10], n%10000), nil
}

// Checksum computes the modulo 10 checksum of the first 68 columns:
// digits count their value, minus signs count one.
func Checksum(line string) int {
	sum := 0
	for i := 0; i < 68 && i < len(line); i++ {
		c := line[i]
		switch {
		case c >= '0' && c <= '9':
			sum += int(c - '0')
		case c == '-':
			sum++
		}
	}
	return sum % 10
}

func field(line string, a, b int) string {
	if a >= len(line) {
		return ""
	}
	if b > len(line) {
		b = len(line)
	}
	return line[a:b]
}

func parseFloatField(line string, a, b int, what string) (float64, error) {
	s := strings.TrimSpace(field(line, a, b))
	if s == "" {
		return 0, nil
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, fmt.Errorf("%s: %q is not a number", what, s)
	}
	return v, nil
}

// parseExp reads the punch-card exponent fields like " 12345-5" (meaning
// 0.12345e-5) the way the reference code does: the mantissa is parsed as a
// decimal fraction and then multiplied by a power of ten.
func parseExp(f string, what string) (float64, error) {
	if len(f) != 8 {
		return 0, fmt.Errorf("%s: field %q is not 8 columns", what, f)
	}
	b := []byte(f)
	sign := b[0]
	digits := b[1:6]
	for i := range digits {
		if digits[i] == ' ' {
			digits[i] = '0'
		}
	}
	mant := "." + string(digits)
	switch sign {
	case '-':
		mant = "-" + mant
	case ' ', '+':
	default:
		return 0, fmt.Errorf("%s: bad sign %q", what, sign)
	}
	m, err := strconv.ParseFloat(mant, 64)
	if err != nil {
		return 0, fmt.Errorf("%s: bad mantissa in %q", what, f)
	}
	es := strings.TrimSpace(string(b[6:8]))
	if es == "" || es == "-" || es == "+" {
		es = "0"
	}
	e, err := strconv.Atoi(es)
	if err != nil {
		return 0, fmt.Errorf("%s: bad exponent in %q", what, f)
	}
	return m * math.Pow10(e), nil
}

// ParseTLE reads the two element lines by their fixed columns. It does not
// reject a bad checksum (the reference code ignores them) but records it.
func ParseTLE(line1, line2 string) (*TLE, error) {
	line1 = strings.TrimRight(line1, "\r\n")
	line2 = strings.TrimRight(line2, "\r\n")
	if len(line1) < 64 || line1[0] != '1' {
		return nil, fmt.Errorf("line 1 must start with '1' and have at least 64 columns")
	}
	if len(line2) < 63 || line2[0] != '2' {
		return nil, fmt.Errorf("line 2 must start with '2' and have at least 63 columns")
	}
	t := &TLE{Line1: line1, Line2: line2}
	t.SatNum = strings.ReplaceAll(field(line1, 2, 7), " ", "0")
	if s2 := strings.ReplaceAll(field(line2, 2, 7), " ", "0"); s2 != t.SatNum {
		return nil, fmt.Errorf("catalog numbers differ: %q and %q", t.SatNum, s2)
	}
	if _, err := DecodeAlpha5(t.SatNum); err != nil {
		return nil, err
	}
	t.Classification = line1[7]
	if t.Classification == ' ' {
		t.Classification = 'U'
	}
	t.IntlDesg = strings.TrimSpace(field(line1, 9, 17))
	yy, err := strconv.Atoi(strings.TrimSpace(field(line1, 18, 20)))
	if err != nil {
		return nil, fmt.Errorf("epoch year: %q", field(line1, 18, 20))
	}
	if yy < 57 {
		t.EpochYear = 2000 + yy
	} else {
		t.EpochYear = 1900 + yy
	}
	if t.EpochDays, err = parseFloatField(line1, 20, 32, "epoch day"); err != nil {
		return nil, err
	}
	if t.NDot, err = parseFloatField(line1, 33, 43, "ndot"); err != nil {
		return nil, err
	}
	if t.NDDot, err = parseExp(field(line1, 44, 52), "nddot"); err != nil {
		return nil, err
	}
	if t.BStar, err = parseExp(field(line1, 53, 61), "bstar"); err != nil {
		return nil, err
	}
	if s := strings.TrimSpace(field(line1, 62, 63)); s != "" {
		t.EphType, _ = strconv.Atoi(s)
	}
	t.ElNum, _ = strconv.Atoi(strings.TrimSpace(field(line1, 64, 68)))

	if t.Incl, err = parseFloatField(line2, 8, 16, "inclination"); err != nil {
		return nil, err
	}
	if t.RAAN, err = parseFloatField(line2, 17, 25, "RAAN"); err != nil {
		return nil, err
	}
	ecc := strings.ReplaceAll(field(line2, 26, 33), " ", "0")
	if t.Ecc, err = strconv.ParseFloat("."+ecc, 64); err != nil {
		return nil, fmt.Errorf("eccentricity: %q", ecc)
	}
	if t.ArgP, err = parseFloatField(line2, 34, 42, "argument of perigee"); err != nil {
		return nil, err
	}
	if t.MeanAnomaly, err = parseFloatField(line2, 43, 51, "mean anomaly"); err != nil {
		return nil, err
	}
	if t.MeanMotion, err = parseFloatField(line2, 52, 63, "mean motion"); err != nil {
		return nil, err
	}
	t.RevNum, _ = strconv.Atoi(strings.TrimSpace(field(line2, 63, 68)))
	if len(line1) >= 69 {
		t.Checksum1OK = int(line1[68]-'0') == Checksum(line1)
	}
	if len(line2) >= 69 {
		t.Checksum2OK = int(line2[68]-'0') == Checksum(line2)
	}
	return t, nil
}

// Epoch returns the element set epoch as a split Julian date, computed
// through days2mdhms and jday exactly as the reference code does.
func (t *TLE) Epoch() (jd, frac float64) {
	mon, day, hr, minute, sec := Days2MDHMS(t.EpochYear, t.EpochDays)
	return JDay(t.EpochYear, mon, day, hr, minute, sec)
}

// ParseTLEs reads a file of element sets: optional name lines followed by
// line 1 and line 2. Lines starting with '#' are skipped.
func ParseTLEs(text string) ([]*TLE, error) {
	var out []*TLE
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	name := ""
	for i := 0; i < len(lines); i++ {
		l := lines[i]
		if strings.TrimSpace(l) == "" || strings.HasPrefix(l, "#") {
			continue
		}
		if l[0] == '1' && len(l) >= 64 && i+1 < len(lines) && strings.HasPrefix(lines[i+1], "2") {
			t, err := ParseTLE(l, lines[i+1])
			if err != nil {
				return out, fmt.Errorf("line %d: %v", i+1, err)
			}
			t.Name = name
			name = ""
			out = append(out, t)
			i++
			continue
		}
		name = strings.TrimSpace(strings.TrimPrefix(l, "0 "))
	}
	return out, nil
}

// FormatTLE writes element values back into the two fixed-column lines,
// with fresh checksums. Values are rounded to the precision of each field.
func FormatTLE(t *TLE) (string, string) {
	expField := func(v float64) string {
		if v == 0 {
			return " 00000-0"
		}
		sign := " "
		if v < 0 {
			sign = "-"
			v = -v
		}
		e := int(math.Floor(math.Log10(v))) + 1
		m := int(math.Round(v / math.Pow10(e) * 1e5))
		if m >= 100000 {
			m /= 10
			e++
		}
		es := "+"
		if e < 0 {
			es = "-"
		}
		ae := e
		if ae < 0 {
			ae = -ae
		}
		return fmt.Sprintf("%s%05d%s%d", sign, m, es, ae)
	}
	ndot := fmt.Sprintf("%.8f", t.NDot)
	if t.NDot >= 0 {
		ndot = " " + strings.TrimPrefix(ndot, "0")
	} else {
		ndot = "-" + strings.TrimPrefix(ndot, "-0")
	}
	yy := t.EpochYear % 100
	l1 := fmt.Sprintf("1 %5s%c %-8s %02d%012.8f %s %s %s %d %4d",
		t.SatNum, t.Classification, t.IntlDesg, yy, t.EpochDays, ndot,
		expField(t.NDDot), expField(t.BStar), t.EphType, t.ElNum%10000)
	ecc := fmt.Sprintf("%.7f", t.Ecc)[2:]
	l2 := fmt.Sprintf("2 %5s %8.4f %8.4f %s %8.4f %8.4f %11.8f%5d",
		t.SatNum, t.Incl, t.RAAN, ecc, t.ArgP, t.MeanAnomaly, t.MeanMotion, t.RevNum%100000)
	l1 += strconv.Itoa(Checksum(l1))
	l2 += strconv.Itoa(Checksum(l2))
	return l1, l2
}
