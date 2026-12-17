package cases

import (
	stded "crypto/ed25519"
	"testing"

	"tiny25519/ed25519"
)

// Every case gets the verdict we expect under each rule set, and Go's own
// crypto/ed25519 agrees with our "go" rule set on all of them.
func TestVerdicts(t *testing.T) {
	cs := All()
	if len(cs) != 14 {
		t.Fatalf("%d cases", len(cs))
	}
	for _, c := range cs {
		for _, o := range Rules {
			err := ed25519.VerifyWithOptions(c.Pub, c.Msg, c.Sig, o)
			if (err == nil) != c.Expect[o.Name] {
				t.Errorf("%s under %s: err=%v, want valid=%v", c.Name, o.Name, err, c.Expect[o.Name])
			}
		}
		if got := stded.Verify(c.Pub, c.Msg, c.Sig); got != c.Expect["go"] {
			t.Errorf("%s: crypto/ed25519 says %v, our go rules say %v", c.Name, got, c.Expect["go"])
		}
	}
}

// Batch verification (cofactored) agrees with single ZIP 215 verification
// case by case, which is the property ZIP 215 was written for.
func TestBatchAgreesWithZIP215(t *testing.T) {
	for _, c := range All() {
		ok, err := ed25519.VerifyBatch([]ed25519.PublicKey{c.Pub}, [][]byte{c.Msg}, [][]byte{c.Sig}, ed25519.ZIP215, nil)
		if err != nil || ok != c.Expect["zip215"] {
			t.Errorf("%s: batch says %v, zip215 says %v", c.Name, ok, c.Expect["zip215"])
		}
	}
}

func TestDeterministic(t *testing.T) {
	a, b := All(), All()
	for i := range a {
		if string(a[i].Sig) != string(b[i].Sig) || string(a[i].Msg) != string(b[i].Msg) {
			t.Fatal("cases are not deterministic")
		}
	}
}
