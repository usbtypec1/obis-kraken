package yiicaptcha

import (
	"bytes"
	"encoding/json"
	"image/png"
	"math"
	"os"
	"testing"
)

// TestParity compares Go log-probs with PyTorch ones dumped to $YCAP_PARITY
// (a JSON list of {file, lp[T][C]}). Skipped when the variable is unset.
func TestParity(t *testing.T) {
	path := os.Getenv("YCAP_PARITY")
	if path == "" {
		t.Skip("YCAP_PARITY not set")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		File string
		LP   [][]float64
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	s, err := New()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		data, err := os.ReadFile("../" + c.File)
		if err != nil {
			t.Fatal(err)
		}
		img, err := png.Decode(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		ws := new(workspace)
		if err := toInk(img, ws.a[:Height*Width]); err != nil {
			t.Fatal(err)
		}
		s.net.forward(ws)
		var maxDiff float64
		for i := range c.LP {
			for k := range c.LP[i] {
				maxDiff = math.Max(maxDiff, math.Abs(c.LP[i][k]-ws.lp[i][k]))
			}
		}
		if maxDiff > 1e-3 {
			t.Errorf("%s: max |diff| = %g", c.File, maxDiff)
		}
		t.Logf("%s: max |diff| = %.2g", c.File, maxDiff)
	}
}
