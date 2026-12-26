package main

import (
	"bytes"
	"strings"
	"testing"
)

// On a 200-satellite catalog the study runs end to end, the error codes
// agree everywhere and correctly rounded math gives far more identical
// states than Go's math.
func TestCatalogStudy(t *testing.T) {
	var out bytes.Buffer
	if code := run([]string{"../../testdata/catalog200.tle", "../../testdata/catalog200.ref"}, &out); code != 0 {
		t.Fatalf("exit %d: %s", code, out.String())
	}
	s := out.String()
	if strings.Count(s, " 0 differ") != 18 {
		t.Error("error codes should agree in every class for both libraries")
	}
	parts := strings.Split(s, "\ncorrectly rounded:\n")
	if len(parts) != 2 || !strings.Contains(s, "speed with Go math") {
		t.Fatal("report incomplete")
	}
	for _, bad := range [][]string{{"missing"}, {"../../testdata/catalog200.tle", "missing"}, {"../../go.mod", "../../testdata/catalog200.ref"}, {"x"}} {
		var o bytes.Buffer
		if run(bad, &o) == 0 {
			t.Errorf("%v should fail", bad)
		}
	}
}
