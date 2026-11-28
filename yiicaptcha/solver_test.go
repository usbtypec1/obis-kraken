package yiicaptcha

import (
	"os"
	"testing"
)

func TestHash(t *testing.T) {
	for code, want := range map[string]int{"libeg": 3166, "widec": 3121, "defogh": 6574} {
		if got := Hash(code); got != want {
			t.Errorf("Hash(%q) = %d, want %d", code, got, want)
		}
	}
}

func TestLengthFromHash(t *testing.T) {
	for h, want := range map[int]int{3007: 5, 3782: 5, 6111: 6, 7686: 6, 3006: 0, 5000: 0, 7687: 0} {
		if got := lengthFromHash(h); got != want {
			t.Errorf("lengthFromHash(%d) = %d, want %d", h, got, want)
		}
	}
}

// testdata/sample.png is a real captcha whose code is "libeg" (hash 3166).
func TestSolveSample(t *testing.T) {
	data, err := os.ReadFile("testdata/sample.png")
	if err != nil {
		t.Fatal(err)
	}
	s, err := New()
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.SolvePNG(data, 3166)
	if err != nil || got != "libeg" {
		t.Fatalf("SolvePNG = %q, %v; want libeg", got, err)
	}
	if _, err := s.SolvePNG(data, 1234); err == nil {
		t.Fatal("expected error for out-of-range hash")
	}
}

func BenchmarkSolvePNG(b *testing.B) {
	data, err := os.ReadFile("testdata/sample.png")
	if err != nil {
		b.Fatal(err)
	}
	s, err := New()
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		s.SolvePNG(data, 3166)
	}
}

func BenchmarkForward(b *testing.B) {
	s, err := New()
	if err != nil {
		b.Fatal(err)
	}
	ws := new(workspace)
	for b.Loop() {
		s.net.forward(ws)
	}
}

func TestGemmMatchesConv2d(t *testing.T) {
	s, err := New()
	if err != nil {
		t.Fatal(err)
	}
	ws := new(workspace)
	in := make([]float32, bufSize)
	for i := range in {
		in[i] = float32((i*7919)%251) / 251
	}
	h, w := Height, Width
	for i := range s.net.layers {
		l := &s.net.layers[i]
		ref := make([]float32, bufSize)
		oh, ow := conv2d(in, h, w, l, ref)
		im2col(in, h, w, l, ws.col[:])
		gemm(l, ws.col[:], oh*ow, ws.conv[:])
		for j := 0; j < l.oc*oh*ow; j++ {
			if d := ref[j] - ws.conv[j]; d > 1e-3 || d < -1e-3 {
				t.Fatalf("layer %d idx %d: conv2d %g gemm %g", i, j, ref[j], ws.conv[j])
			}
		}
		h, w = oh/l.poolH, ow/l.poolW
		for j := range in[:l.oc*h*w] { // feed a fresh pattern of the right size
			in[j] = float32((j*104729)%257)/257 - 0.5
		}
	}
}
