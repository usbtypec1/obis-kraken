package yiicaptcha

// Fast convolution: im2col + GEMM with a 4x8 register-blocked micro-kernel.
//
//	col[k][n]  k = (ic*kh+ky)*kw+kx, n = y*ow+x       (K x N)
//	out[oc][n] = b[oc] + sum_k wt[k][oc] * col[k][n]   (OC x N)
//
// wt is the weight matrix transposed to K x OC so the 4 weights used per k
// are contiguous.

// colSize bounds K*N over all layers (largest: layer 2, 72 x 1380).
const colSize = 1 << 17

func (l *layer) pack() {
	k := l.ic * l.kh * l.kw
	l.wt = make([]float32, k*l.oc)
	for oc := 0; oc < l.oc; oc++ {
		for i := 0; i < k; i++ {
			l.wt[i*l.oc+oc] = l.w[oc*k+i]
		}
	}
}

func im2col(in []float32, h, w int, l *layer, col []float32) (oh, ow int) {
	oh = h + 2*l.ph - l.kh + 1
	ow = w + 2*l.pw - l.kw + 1
	n := oh * ow
	k := 0
	for ic := 0; ic < l.ic; ic++ {
		inp := in[ic*h*w : (ic+1)*h*w]
		for ky := 0; ky < l.kh; ky++ {
			for kx := 0; kx < l.kw; kx++ {
				row := col[k*n : (k+1)*n]
				k++
				for y := 0; y < oh; y++ {
					dst := row[y*ow : (y+1)*ow]
					iy := y + ky - l.ph
					if iy < 0 || iy >= h {
						clear(dst)
						continue
					}
					src := inp[iy*w : (iy+1)*w]
					// x + kx - pw in [0, w)
					x0, x1 := max(0, l.pw-kx), min(ow, w+l.pw-kx)
					clear(dst[:x0])
					copy(dst[x0:x1], src[x0+kx-l.pw:x1+kx-l.pw])
					clear(dst[x1:])
				}
			}
		}
	}
	return oh, ow
}

// gemm: out (OC x N) = wt^T (OC x K) * col (K x N) + bias.
func gemm(l *layer, col []float32, n int, out []float32) {
	K, OC := l.ic*l.kh*l.kw, l.oc
	wt, b := l.wt, l.b
	oc := 0
	for ; oc+4 <= OC; oc += 4 {
		o0 := out[(oc+0)*n : (oc+1)*n]
		o1 := out[(oc+1)*n : (oc+2)*n]
		o2 := out[(oc+2)*n : (oc+3)*n]
		o3 := out[(oc+3)*n : (oc+4)*n]
		b0, b1, b2, b3 := b[oc], b[oc+1], b[oc+2], b[oc+3]
		j := 0
		for ; j+8 <= n; j += 8 {
			a00, a01, a02, a03, a04, a05, a06, a07 := b0, b0, b0, b0, b0, b0, b0, b0
			a10, a11, a12, a13, a14, a15, a16, a17 := b1, b1, b1, b1, b1, b1, b1, b1
			a20, a21, a22, a23, a24, a25, a26, a27 := b2, b2, b2, b2, b2, b2, b2, b2
			a30, a31, a32, a33, a34, a35, a36, a37 := b3, b3, b3, b3, b3, b3, b3, b3
			for k := 0; k < K; k++ {
				w := wt[k*OC+oc : k*OC+oc+4 : k*OC+oc+4]
				c := col[k*n+j : k*n+j+8 : k*n+j+8]
				w0, w1, w2, w3 := w[0], w[1], w[2], w[3]
				c0, c1, c2, c3, c4, c5, c6, c7 := c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]
				a00 += w0 * c0
				a01 += w0 * c1
				a02 += w0 * c2
				a03 += w0 * c3
				a04 += w0 * c4
				a05 += w0 * c5
				a06 += w0 * c6
				a07 += w0 * c7
				a10 += w1 * c0
				a11 += w1 * c1
				a12 += w1 * c2
				a13 += w1 * c3
				a14 += w1 * c4
				a15 += w1 * c5
				a16 += w1 * c6
				a17 += w1 * c7
				a20 += w2 * c0
				a21 += w2 * c1
				a22 += w2 * c2
				a23 += w2 * c3
				a24 += w2 * c4
				a25 += w2 * c5
				a26 += w2 * c6
				a27 += w2 * c7
				a30 += w3 * c0
				a31 += w3 * c1
				a32 += w3 * c2
				a33 += w3 * c3
				a34 += w3 * c4
				a35 += w3 * c5
				a36 += w3 * c6
				a37 += w3 * c7
			}
			o0[j], o0[j+1], o0[j+2], o0[j+3], o0[j+4], o0[j+5], o0[j+6], o0[j+7] = a00, a01, a02, a03, a04, a05, a06, a07
			o1[j], o1[j+1], o1[j+2], o1[j+3], o1[j+4], o1[j+5], o1[j+6], o1[j+7] = a10, a11, a12, a13, a14, a15, a16, a17
			o2[j], o2[j+1], o2[j+2], o2[j+3], o2[j+4], o2[j+5], o2[j+6], o2[j+7] = a20, a21, a22, a23, a24, a25, a26, a27
			o3[j], o3[j+1], o3[j+2], o3[j+3], o3[j+4], o3[j+5], o3[j+6], o3[j+7] = a30, a31, a32, a33, a34, a35, a36, a37
		}
		for ; j < n; j++ { // column tail
			a0, a1, a2, a3 := b0, b1, b2, b3
			for k := 0; k < K; k++ {
				c := col[k*n+j]
				w := wt[k*OC+oc : k*OC+oc+4 : k*OC+oc+4]
				a0 += w[0] * c
				a1 += w[1] * c
				a2 += w[2] * c
				a3 += w[3] * c
			}
			o0[j], o1[j], o2[j], o3[j] = a0, a1, a2, a3
		}
	}
	for ; oc < OC; oc++ { // row tail
		o := out[oc*n : (oc+1)*n]
		for j := range o {
			o[j] = b[oc]
		}
		for k := 0; k < K; k++ {
			w := wt[k*OC+oc]
			c := col[k*n : (k+1)*n]
			for j := range o {
				o[j] += w * c[j]
			}
		}
	}
}
