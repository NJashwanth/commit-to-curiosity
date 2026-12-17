package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func call(t *testing.T, stdin string, args ...string) (int, string, string) {
	t.Helper()
	var out, errb bytes.Buffer
	code := run(args, strings.NewReader(stdin), &out, &errb)
	return code, out.String(), errb.String()
}

const seed = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
const pub = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
const sigEmpty = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"

func TestKeygenSignVerify(t *testing.T) {
	code, out, _ := call(t, "", "keygen", "-seed", seed)
	if code != 0 || !strings.Contains(out, pub) {
		t.Fatalf("keygen: %d %q", code, out)
	}
	code, out, _ = call(t, "", "keygen")
	if code != 0 || len(strings.Fields(out)) != 4 {
		t.Fatalf("random keygen: %q", out)
	}
	code, out, _ = call(t, "", "sign", "-seed", seed, "-msg", "")
	if code != 0 || strings.TrimSpace(out) != sigEmpty {
		t.Fatalf("sign: %q", out)
	}
	code, out, _ = call(t, "", "verify", "-pub", pub, "-sig", sigEmpty, "-rules", "all")
	if code != 0 || strings.Count(out, "valid") != 4 {
		t.Fatalf("verify: %d %q", code, out)
	}
	code, out, _ = call(t, "", "verify", "-pub", pub, "-sig", sigEmpty, "-msg", "x")
	if code != 1 || !strings.Contains(out, "invalid") {
		t.Fatalf("verify bad: %d %q", code, out)
	}
	// Message from stdin and from a file.
	code, out, _ = call(t, "hello", "sign", "-seed", seed, "-in", "-")
	sigHello := strings.TrimSpace(out)
	f := filepath.Join(t.TempDir(), "m")
	os.WriteFile(f, []byte("hello"), 0o600)
	code2, out2, _ := call(t, "", "verify", "-pub", pub, "-sig", sigHello, "-in", f)
	if code != 0 || code2 != 0 || !strings.Contains(out2, "valid") {
		t.Fatalf("stdin/file: %q %q", out, out2)
	}
}

func TestErrors(t *testing.T) {
	cases := [][]string{
		{},
		{"nope"},
		{"keygen", "-seed", "abc"},
		{"keygen", "-bogus"},
		{"sign", "-seed", "zz"},
		{"sign", "-seed", seed, "-msg", "a", "-in", "b"},
		{"sign", "-seed", seed, "-in", "/does/not/exist"},
		{"sign", "-bogus"},
		{"verify", "-pub", "00"},
		{"verify", "-pub", pub, "-sig", "zz"},
		{"verify", "-pub", pub, "-sig", sigEmpty, "-rules", "nope"},
		{"verify", "-pub", pub, "-sig", sigEmpty, "-msg", "a", "-in", "b"},
		{"verify", "-bogus"},
		{"x25519", "-priv", "00"},
		{"x25519", "-priv", seed, "-peer", "00"},
		{"x25519", "-priv", seed, "-peer", strings.Repeat("00", 32)},
		{"x25519", "-bogus"},
		{"cases", "-bogus"},
		{"bench", "-bogus"},
		{"timing", "-bogus"},
	}
	for _, c := range cases {
		if code, _, _ := call(t, "", c...); code == 0 {
			t.Errorf("%v: expected failure", c)
		}
	}
	if code, out, _ := call(t, "", "help"); code != 0 || !strings.Contains(out, "usage") {
		t.Fatal("help")
	}
}

func TestX25519(t *testing.T) {
	a := "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"
	bPub := "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
	_, out, _ := call(t, "", "x25519", "-priv", a)
	if strings.TrimSpace(out) != "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a" {
		t.Fatalf("pub %q", out)
	}
	_, out, _ = call(t, "", "x25519", "-priv", a, "-peer", bPub)
	if strings.TrimSpace(out) != "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742" {
		t.Fatalf("shared %q", out)
	}
}

func TestCasesBenchTiming(t *testing.T) {
	code, out, _ := call(t, "", "cases")
	if code != 0 || !strings.Contains(out, "mixed-order R") {
		t.Fatalf("cases: %q", out)
	}
	code, out, _ = call(t, "", "cases", "-json")
	var js []map[string]any
	if code != 0 || json.Unmarshal([]byte(out), &js) != nil || len(js) != 14 {
		t.Fatalf("cases json: %q", out)
	}
	code, out, _ = call(t, "", "bench", "-quick")
	if code != 0 || !strings.Contains(out, "Ed25519 verify") || !strings.Contains(out, "batch size") {
		t.Fatalf("bench: %q", out)
	}
	code, out, _ = call(t, "", "timing", "-n", "400")
	if code != 0 || !strings.Contains(out, "leaky ladder") {
		t.Fatalf("timing: %q", out)
	}
	if fmtNs(12) != "12 ns" || fmtNs(1500) != "1.5 us" {
		t.Fatal("fmtNs")
	}
}
