// Package yiicaptcha solves Yii2 CaptchaAction images (120x46, lowercase a-z,
// 5-6 letters) with a tiny embedded CNN+CTC model and uses the client-side
// validation hash to pick the right answer among the model's candidates.
package yiicaptcha

import (
	"bytes"
	_ "embed"
	"errors"
	"fmt"
	"image"
	"image/png"
	"sync"
)

//go:embed weights.bin
var weights []byte

// ErrNoMatch means no candidate matched the hash: fetch a new captcha
// (?refresh=1) and retry instead of submitting a wrong answer.
var ErrNoMatch = errors.New("yiicaptcha: no candidate matches hash")

// NoHash disables the hash constraint (the plain best guess is returned).
const NoHash = -1

// Solver is safe for concurrent use.
type Solver struct {
	net  *net
	pool sync.Pool
	// BeamWidth is the CTC beam size used with a hash (default 32).
	BeamWidth int
}

// New loads the embedded model.
func New() (*Solver, error) {
	n, err := loadNet(weights)
	if err != nil {
		return nil, err
	}
	s := &Solver{net: n, BeamWidth: 32}
	s.pool.New = func() any { return new(workspace) }
	return s, nil
}

// Hash is yii\captcha\CaptchaAction::generateValidationHash.
func Hash(code string) int {
	h := 0
	for i := 0; i < len(code); i++ {
		h += int(code[i]) << i
	}
	return h
}

// SolvePNG decodes a PNG and solves it. hash is the value from the page
// (yii.validation.captcha "hash") or from ?refresh=1 ("hash2" for
// case-insensitive validators; equal to "hash1" for lowercase codes), or NoHash.
func (s *Solver) SolvePNG(data []byte, hash int) (string, error) {
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return "", fmt.Errorf("yiicaptcha: decode: %w", err)
	}
	return s.Solve(img, hash)
}

// Solve recognizes the captcha in img.
func (s *Solver) Solve(img image.Image, hash int) (string, error) {
	ws := s.pool.Get().(*workspace)
	defer s.pool.Put(ws)
	if err := toInk(img, ws.a[:Height*Width]); err != nil {
		return "", err
	}
	s.net.forward(ws)
	if hash == NoHash {
		return greedy(&ws.lp), nil
	}
	length := lengthFromHash(hash)
	if length == 0 {
		return "", fmt.Errorf("yiicaptcha: hash %d is not a 5-6 letter code", hash)
	}
	// Fast path: the single most likely path already satisfies the hash.
	if g := greedy(&ws.lp); len(g) == length && Hash(g) == hash {
		return g, nil
	}
	return beamSearch(&ws.lp, length, hash, s.BeamWidth)
}

// toInk writes 1 - gray/255 (PIL "L" conversion) into dst.
func toInk(img image.Image, dst []float32) error {
	b := img.Bounds()
	if b.Dx() != Width || b.Dy() != Height {
		return fmt.Errorf("yiicaptcha: image is %dx%d, want %dx%d", b.Dx(), b.Dy(), Width, Height)
	}
	const inv = 1.0 / 255
	lum := func(r, g, bl uint32) float32 { // 8-bit inputs
		l := (r*19595 + g*38470 + bl*7471 + 0x8000) >> 16
		return float32(255-l) * inv
	}
	switch m := img.(type) {
	case *image.RGBA:
		for y := 0; y < Height; y++ {
			row := m.Pix[(y)*m.Stride : y*m.Stride+4*Width]
			for x := 0; x < Width; x++ {
				p := row[4*x : 4*x+3]
				dst[y*Width+x] = lum(uint32(p[0]), uint32(p[1]), uint32(p[2]))
			}
		}
	case *image.NRGBA:
		for y := 0; y < Height; y++ {
			row := m.Pix[(y)*m.Stride : y*m.Stride+4*Width]
			for x := 0; x < Width; x++ {
				p := row[4*x : 4*x+3]
				dst[y*Width+x] = lum(uint32(p[0]), uint32(p[1]), uint32(p[2]))
			}
		}
	default:
		for y := 0; y < Height; y++ {
			for x := 0; x < Width; x++ {
				r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
				dst[y*Width+x] = lum(r>>8, g>>8, bl>>8)
			}
		}
	}
	return nil
}
