package yiicaptcha

import (
	"math"
	"sort"
)

const (
	minChar = 'a'
	maxChar = 'z'
)

// lengthFromHash: 5-letter hashes lie in [97*31, 122*31], 6-letter ones in
// [97*63, 122*63]; the ranges do not overlap.
func lengthFromHash(h int) int {
	for _, n := range []int{5, 6} {
		w := 1<<n - 1
		if h >= minChar*w && h <= maxChar*w {
			return n
		}
	}
	return 0
}

func greedy(lp *[steps][numClasses]float64) string {
	out := make([]byte, 0, 8)
	prev := 0
	for t := 0; t < steps; t++ {
		best := 0
		for k := 1; k < numClasses; k++ {
			if lp[t][k] > lp[t][best] {
				best = k
			}
		}
		if best != prev && best != 0 {
			out = append(out, byte('a'+best-1))
		}
		prev = best
	}
	return string(out)
}

// prefix is a candidate label sequence packed as 5 bits per class (1..26).
type prefix struct {
	key  uint32 // packed classes, first char in the low bits
	n    int    // length
	last int    // last class, 0 if empty
	h    int    // partial hash: sum(ord(c) << i)
	pb   float64
	pnb  float64
}

func (p *prefix) total() float64 { return logAdd(p.pb, p.pnb) }

var negInf = math.Inf(-1)

func logAdd(a, b float64) float64 {
	if a == negInf {
		return b
	}
	if b == negInf {
		return a
	}
	if a < b {
		a, b = b, a
	}
	return a + math.Log1p(math.Exp(b-a))
}

// pruneLogP skips classes with probability below e^-12 at a time step.
const pruneLogP = -12

// beamSearch is CTC prefix beam search restricted to sequences of exactly
// `length` letters whose Yii2 hash equals `hash`. Extensions that can no
// longer reach the hash are cut early, so the beam is spent only on
// consistent candidates. Returns the most probable consistent sequence.
func beamSearch(lp *[steps][numClasses]float64, length, hash, width int) (string, error) {
	// remaining positions i in [n, length) contribute c<<i, c in [a..z].
	feasible := func(n, h int) bool {
		rest := (1 << length) - (1 << n)
		d := hash - h
		return d >= minChar*rest && d <= maxChar*rest
	}

	beam := []prefix{{pb: 0, pnb: negInf}}
	next := make(map[uint32]*prefix, width*numClasses)
	store := make([]prefix, 0, width*numClasses)
	get := func(base *prefix, c int) *prefix {
		key, n, h, last := base.key, base.n, base.h, base.last
		if c != 0 {
			key |= uint32(c) << (5 * n)
			h += ('a' + c - 1) << n
			n++
			last = c
		}
		// key alone is unique per (n) because classes are non-zero.
		if p, ok := next[key]; ok {
			return p
		}
		store = append(store, prefix{key: key, n: n, last: last, h: h, pb: negInf, pnb: negInf})
		p := &store[len(store)-1]
		next[key] = p
		return p
	}

	for t := 0; t < steps; t++ {
		clear(next)
		store = store[:0]
		row := &lp[t]
		for i := range beam {
			p := &beam[i]
			tot := p.total()
			// stay: emit blank, or repeat last char (collapses)
			q := get(p, 0)
			q.pb = logAdd(q.pb, tot+row[0])
			if p.last != 0 {
				q.pnb = logAdd(q.pnb, p.pnb+row[p.last])
			}
			if p.n == length {
				continue
			}
			for c := 1; c < numClasses; c++ {
				if row[c] < pruneLogP {
					continue
				}
				if !feasible(p.n+1, p.h+(('a'+c-1)<<p.n)) {
					continue
				}
				r := get(p, c)
				if c == p.last {
					// same char again needs a blank in between
					r.pnb = logAdd(r.pnb, p.pb+row[c])
				} else {
					r.pnb = logAdd(r.pnb, tot+row[c])
				}
			}
		}
		// store never reallocates: at most len(beam)*numClasses entries per step.
		beam = beam[:0]
		for _, p := range next {
			beam = append(beam, *p)
		}
		sort.Slice(beam, func(i, j int) bool { return beam[i].total() > beam[j].total() })
		if len(beam) > width {
			beam = beam[:width]
		}
	}

	for i := range beam { // sorted by probability
		p := &beam[i]
		if p.n == length && p.h == hash {
			out := make([]byte, p.n)
			for j := 0; j < p.n; j++ {
				out[j] = byte('a' + (p.key>>(5*j))&31 - 1)
			}
			return string(out), nil
		}
	}
	return "", ErrNoMatch
}
