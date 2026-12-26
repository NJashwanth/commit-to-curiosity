package sgp4

import (
	"math"
	"time"
)

// JDay converts a calendar date to a Julian date split into a whole part
// ending in .5 and a day fraction, as Vallado's jday does. Keeping the
// fraction apart keeps sub-microsecond precision.
func JDay(year, mon, day, hr, minute int, sec float64) (jd, frac float64) {
	jd = 367.0*float64(year) -
		math.Floor(float64(7*(year+int(math.Floor(float64(mon+9)/12.0))))*0.25) +
		math.Floor(float64(275*mon)/9.0) +
		float64(day) + 1721013.5
	frac = (sec + float64(minute)*60.0 + float64(hr)*3600.0) / 86400.0
	if math.Abs(frac) > 1.0 {
		dtt := math.Floor(frac)
		jd += dtt
		frac -= dtt
	}
	return jd, frac
}

// Days2MDHMS splits a day-of-year with fraction (1.0 is January 1 at 0h)
// into month, day, hour, minute and second.
func Days2MDHMS(year int, days float64) (mon, day, hr, minute int, sec float64) {
	lmonth := [13]int{0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31}
	dayofyr := int(math.Floor(days))
	if year%4 == 0 {
		lmonth[2] = 29
	}
	i, inttemp := 1, 0
	for dayofyr > inttemp+lmonth[i] && i < 12 {
		inttemp += lmonth[i]
		i++
	}
	mon = i
	day = dayofyr - inttemp
	temp := (days - float64(dayofyr)) * 24.0
	hr = int(math.Floor(temp))
	temp = (temp - float64(hr)) * 60.0
	minute = int(math.Floor(temp))
	sec = (temp - float64(minute)) * 60.0
	return
}

// InvJDay converts a split Julian date back to a calendar date.
func InvJDay(jd, jdfrac float64) (year, mon, day, hr, minute int, sec float64) {
	if math.Abs(jdfrac) >= 1.0 {
		jd += math.Floor(jdfrac)
		jdfrac -= math.Floor(jdfrac)
	}
	dt := jd - math.Floor(jd) - 0.5
	if math.Abs(dt) > 0.00000001 {
		jd -= dt
		jdfrac += dt
	}
	temp := jd - 2415019.5
	tu := temp / 365.25
	year = 1900 + int(math.Floor(tu))
	leapyrs := int(math.Floor(float64(year-1901) * 0.25))
	days := math.Floor(temp - (float64(year-1900)*365.0 + float64(leapyrs)))
	if days+jdfrac < 1.0 {
		year--
		leapyrs = int(math.Floor(float64(year-1901) * 0.25))
		days = math.Floor(temp - (float64(year-1900)*365.0 + float64(leapyrs)))
	}
	mon, day, hr, minute, sec = Days2MDHMS(year, days+jdfrac)
	return
}

// GSTime returns Greenwich mean sidereal time in radians for a UT1 Julian
// date, using the IAU-82 polynomial that SGP4 is defined with.
func GSTime(jdut1 float64) float64 {
	tut1 := (jdut1 - 2451545.0) / 36525.0
	temp := -6.2e-6*tut1*tut1*tut1 + 0.093104*tut1*tut1 +
		(876600.0*3600+8640184.812866)*tut1 + 67310.54841
	temp = math.Mod(temp*deg2rad/240.0, twoPi)
	if temp < 0.0 {
		temp += twoPi
	}
	return temp
}

// JDFromTime converts a Go time (taken as UTC) to a split Julian date.
func JDFromTime(t time.Time) (jd, frac float64) {
	t = t.UTC()
	y, m, d := t.Date()
	sec := float64(t.Second()) + float64(t.Nanosecond())*1e-9
	return JDay(y, int(m), d, t.Hour(), t.Minute(), sec)
}

// TimeFromJD converts a split Julian date to a Go time in UTC, rounded to
// the microsecond.
func TimeFromJD(jd, frac float64) time.Time {
	d := jd - 2440587.5 // days since 1970-01-01 0h
	days := math.Floor(d)
	rem := (d - days) + frac
	extra := math.Floor(rem)
	days += extra
	rem -= extra
	us := math.Round(rem * 86400e6)
	return time.Unix(int64(days)*86400, 0).UTC().Add(time.Duration(us) * time.Microsecond)
}
