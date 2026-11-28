package yiicaptcha

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// Image geometry and alphabet. Must match train/model.py.
const (
	Height     = 46
	Width      = 120
	steps      = 30 // CTC time steps (output width)
	numClasses = 27 // 0 = blank, 1..26 = 'a'..'z'
)

// layerSpec mirrors Net.features in train/model.py.
type layerSpec struct {
	ph, pw int  // padding
	relu   bool // apply ReLU after conv
	poolH  int  // max-pool (poolH x poolW), 1 = none
	poolW  int
}

var specs = []layerSpec{
	{ph: 1, pw: 1, relu: true, poolH: 2, poolW: 2},  // 1 -> 8,   46x120 -> 23x60
	{ph: 1, pw: 1, relu: true, poolH: 2, poolW: 2},  // 8 -> 24,  23x60  -> 11x30
	{ph: 1, pw: 1, relu: true, poolH: 2, poolW: 1},  // 24 -> 32, 11x30  -> 5x30
	{ph: 1, pw: 1, relu: true, poolH: 1, poolW: 1},  // 32 -> 48, 5x30
	{ph: 0, pw: 1, relu: true, poolH: 1, poolW: 1},  // 48 -> 96, k(5,3): 5x30 -> 1x30
	{ph: 0, pw: 0, relu: false, poolH: 1, poolW: 1}, // 96 -> 27, 1x1
}

type layer struct {
	layerSpec
	oc, ic, kh, kw int
	w, b           []float32
	wt             []float32 // w transposed to K x OC (see gemm.go)
}

// bufSize is the largest intermediate tensor (first conv output: 8x46x120).
const bufSize = 8 * Height * Width

type net struct {
	layers []layer
}

func loadNet(data []byte) (*net, error) {
	if len(data) < 8 || string(data[:4]) != "YCAP" {
		return nil, errors.New("yiicaptcha: bad weights header")
	}
	n := int(binary.LittleEndian.Uint32(data[4:]))
	if n != len(specs) {
		return nil, fmt.Errorf("yiicaptcha: weights have %d layers, want %d", n, len(specs))
	}
	off := 8
	readF32 := func(cnt int) ([]float32, error) {
		if off+4*cnt > len(data) {
			return nil, errors.New("yiicaptcha: truncated weights")
		}
		out := make([]float32, cnt)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[off+4*i:]))
		}
		off += 4 * cnt
		return out, nil
	}
	nt := &net{}
	ic, h, w := 1, Height, Width
	for i := 0; i < n; i++ {
		if off+16 > len(data) {
			return nil, errors.New("yiicaptcha: truncated weights")
		}
		l := layer{layerSpec: specs[i]}
		l.oc = int(binary.LittleEndian.Uint32(data[off:]))
		l.ic = int(binary.LittleEndian.Uint32(data[off+4:]))
		l.kh = int(binary.LittleEndian.Uint32(data[off+8:]))
		l.kw = int(binary.LittleEndian.Uint32(data[off+12:]))
		off += 16
		if l.ic != ic {
			return nil, fmt.Errorf("yiicaptcha: layer %d has %d inputs, want %d", i, l.ic, ic)
		}
		var err error
		if l.w, err = readF32(l.oc * l.ic * l.kh * l.kw); err != nil {
			return nil, err
		}
		if l.b, err = readF32(l.oc); err != nil {
			return nil, err
		}
		convH, convW := h+2*l.ph-l.kh+1, w+2*l.pw-l.kw+1
		if l.ic*l.kh*l.kw*convH*convW > colSize {
			return nil, fmt.Errorf("yiicaptcha: layer %d im2col too large", i)
		}
		l.pack()
		h, w = convH/l.poolH, convW/l.poolW
		if l.oc*h*w > bufSize {
			return nil, fmt.Errorf("yiicaptcha: layer %d output too large", i)
		}
		ic = l.oc
		nt.layers = append(nt.layers, l)
	}
	if ic != numClasses || h != 1 || w != steps {
		return nil, fmt.Errorf("yiicaptcha: output %dx%dx%d, want %dx1x%d", ic, h, w, numClasses, steps)
	}
	return nt, nil
}

// workspace holds reusable buffers for one forward pass.
type workspace struct {
	a, b [bufSize]float32
	conv [bufSize]float32
	col  [colSize]float32
	lp   [steps][numClasses]float64 // log-probabilities
}

// forward runs the network on ws.a (1 x Height x Width) and fills ws.lp.
func (n *net) forward(ws *workspace) {
	in, out := ws.a[:], ws.b[:]
	h, w := Height, Width
	for i := range n.layers {
		l := &n.layers[i]
		oh, ow := im2col(in, h, w, l, ws.col[:])
		gemm(l, ws.col[:], oh*ow, ws.conv[:])
		if l.poolH == 1 && l.poolW == 1 {
			size := l.oc * oh * ow
			copy(out[:size], ws.conv[:size])
			if l.relu {
				relu(out[:size])
			}
		} else {
			oh, ow = maxPoolRelu(ws.conv[:], l.oc, oh, ow, l.poolH, l.poolW, out, l.relu)
		}
		in, out = out, in
		h, w = oh, ow
	}
	// in: numClasses x 1 x steps -> log_softmax over classes per step.
	for t := 0; t < steps; t++ {
		m := float32(math.Inf(-1))
		for k := 0; k < numClasses; k++ {
			if v := in[k*steps+t]; v > m {
				m = v
			}
		}
		var s float64
		for k := 0; k < numClasses; k++ {
			s += math.Exp(float64(in[k*steps+t] - m))
		}
		ls := float64(m) + math.Log(s)
		for k := 0; k < numClasses; k++ {
			ws.lp[t][k] = float64(in[k*steps+t]) - ls
		}
	}
}

// conv2d is the straightforward reference convolution (CHW, zero padding);
// forward uses im2col+gemm, conv2d is kept to cross-check it in tests.
func conv2d(in []float32, h, w int, l *layer, out []float32) (oh, ow int) {
	oh = h + 2*l.ph - l.kh + 1
	ow = w + 2*l.pw - l.kw + 1
	plane := oh * ow
	for oc := 0; oc < l.oc; oc++ {
		o := out[oc*plane : (oc+1)*plane]
		bias := l.b[oc]
		for i := range o {
			o[i] = bias
		}
		for ic := 0; ic < l.ic; ic++ {
			inp := in[ic*h*w : (ic+1)*h*w]
			wk := l.w[(oc*l.ic+ic)*l.kh*l.kw : (oc*l.ic+ic+1)*l.kh*l.kw]
			for ky := 0; ky < l.kh; ky++ {
				y0, y1 := max(0, l.ph-ky), min(oh, h+l.ph-ky)
				for kx := 0; kx < l.kw; kx++ {
					wt := wk[ky*l.kw+kx]
					if wt == 0 {
						continue
					}
					x0, x1 := max(0, l.pw-kx), min(ow, w+l.pw-kx)
					n := x1 - x0
					for y := y0; y < y1; y++ {
						orow := o[y*ow+x0 : y*ow+x0+n]
						is := (y+ky-l.ph)*w + x0 + kx - l.pw
						irow := inp[is : is+n]
						for i := range orow {
							orow[i] += wt * irow[i]
						}
					}
				}
			}
		}
	}
	return oh, ow
}

func relu(x []float32) {
	for i, v := range x {
		if v < 0 {
			x[i] = 0
		}
	}
}

// maxPoolRelu applies (optional) ReLU then max-pool with stride = kernel, floor mode.
func maxPoolRelu(in []float32, c, h, w, ph, pw int, out []float32, doRelu bool) (oh, ow int) {
	oh, ow = h/ph, w/pw
	if pw == 1 || pw == 2 {
		maxPool2(in, c, h, w, ph, pw, out, doRelu)
		return oh, ow
	}
	for ch := 0; ch < c; ch++ {
		src := in[ch*h*w : (ch+1)*h*w]
		dst := out[ch*oh*ow : (ch+1)*oh*ow]
		for y := 0; y < oh; y++ {
			for x := 0; x < ow; x++ {
				m := float32(math.Inf(-1))
				for dy := 0; dy < ph; dy++ {
					row := src[(y*ph+dy)*w+x*pw : (y*ph+dy)*w+x*pw+pw]
					for _, v := range row {
						if v > m {
							m = v
						}
					}
				}
				if doRelu && m < 0 {
					m = 0
				}
				dst[y*ow+x] = m
			}
		}
	}
	return oh, ow
}

// maxPool2 is maxPoolRelu specialised for 2x2 and 2x1 windows.
func maxPool2(in []float32, c, h, w, ph, pw int, out []float32, doRelu bool) {
	oh, ow := h/ph, w/pw
	var floor float32 = float32(math.Inf(-1))
	if doRelu {
		floor = 0
	}
	for ch := 0; ch < c; ch++ {
		src := in[ch*h*w : (ch+1)*h*w]
		dst := out[ch*oh*ow : (ch+1)*oh*ow]
		for y := 0; y < oh; y++ {
			r0 := src[(y*ph)*w : (y*ph+1)*w]
			r1 := r0
			if ph == 2 {
				r1 = src[(y*ph+1)*w : (y*ph+2)*w]
			}
			d := dst[y*ow : (y+1)*ow]
			if pw == 2 {
				for x := range d {
					m := max(r0[2*x], r0[2*x+1], r1[2*x], r1[2*x+1], floor)
					d[x] = m
				}
			} else {
				for x := range d {
					d[x] = max(r0[x], r1[x], floor)
				}
			}
		}
	}
}
