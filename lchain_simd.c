/* The first part of mg_lchain_dp() with vectors: fill f[], p[] and v[]. Built once for AVX2 and once for AVX-512BW.
 * The scores of a block of predecessors are computed at once. Then those that can be chained are visited one by one, as
 * in the scalar loop, so the output is the same. This needs a single segment, and no fused multiply-add. */
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include "mmpriv.h"
#include "kalloc.h"

#if defined(__AVX512BW__)
#define FILL mg_lchain_fill_avx512
#define VEC 16
typedef __m512i vi_t; typedef __m512 vf_t;
#define V(op) _mm512_##op
#define vi_loadu(p) _mm512_loadu_si512(p)
#define vi_storeu(p, a) _mm512_storeu_si512(p, a)
#define vi_and(a, b) _mm512_and_si512(a, b)
#define vi_cast(a) _mm512_castps_si512(a)
#define vf_cast(a) _mm512_castsi512_ps(a)
#define vi_gt(a, b) ((uint32_t)_mm512_cmpgt_epi32_mask(a, b))
#define vf_sel(a, b, m) _mm512_mask_blend_ps((__mmask16)(m), a, b)
#define vi_keep(m, a) _mm512_maskz_mov_epi32((__mmask16)(m), a)
#elif defined(__AVX2__)
#define FILL mg_lchain_fill_avx2
#define VEC 8
typedef __m256i vi_t; typedef __m256 vf_t;
#define V(op) _mm256_##op
#define vi_loadu(p) _mm256_loadu_si256((const __m256i*)(p))
#define vi_storeu(p, a) _mm256_storeu_si256((__m256i*)(p), a)
#define vi_and(a, b) _mm256_and_si256(a, b)
#define vi_cast(a) _mm256_castps_si256(a)
#define vf_cast(a) _mm256_castsi256_ps(a)
#endif

#define VALL ((1U<<VEC) - 1)

void FILL(void *km, int max_dist_x, int max_dist_y, int bw, int max_skip, int max_iter, float chn_pen_gap, float chn_pen_skip, int is_cdna,
		  int64_t n, const mm128_t *a, int32_t *f0, int64_t *p, int32_t *v, int32_t *t)
{
	int64_t i, j, max_ii, st = 0;
	int32_t *mem, *r, *q, *w, *f, max_dq = max_dist_x < max_dist_y? max_dist_x : max_dist_y;
	const vi_t one = V(set1_epi32)(1), zero = V(set1_epi32)(0), vdq = V(set1_epi32)(max_dq), vbw = V(set1_epi32)(bw);
	const vf_t pg = V(set1_ps)(chn_pen_gap), ps = V(set1_ps)(chn_pen_skip), half = V(set1_ps)(.5f);
	const vf_t c2 = V(set1_ps)(-0.34484843f), c1 = V(set1_ps)(2.02466578f), c0 = V(set1_ps)(0.67487759f);
	const vi_t eb = V(set1_epi32)(255), e0 = V(set1_epi32)(128), ma = V(set1_epi32)(~(255<<23)), mb = V(set1_epi32)(127<<23);

	mem = Kmalloc(km, int32_t, (n + VEC) * 4); // with room before each array, as the vectors end at _j_
	r = mem + VEC, q = r + n + VEC, w = q + n + VEC, f = w + n + VEC;
	memset(mem, 0, VEC * 4);
	for (i = 0; i < n; ++i)
		r[i] = (int32_t)a[i].x, q[i] = (int32_t)a[i].y, w[i] = a[i].y>>32&0xff;
	for (i = 0, max_ii = -1; i < n; ++i) {
		int64_t max_j = -1, end_j;
		int32_t max_f = w[i], n_skip = 0;
		const vi_t vr = V(set1_epi32)(r[i]), vq = V(set1_epi32)(q[i]);
		while (st < i && (a[i].x>>32 != a[st].x>>32 || a[i].x > a[st].x + max_dist_x)) ++st;
		if (i - st > max_iter) st = i - max_iter;
		for (j = i - 1; j >= st; j -= VEC) {
			int32_t s[VEC];
			int64_t j0 = j - (VEC - 1);
			uint32_t m;
			vi_t dr = V(sub_epi32)(vr, vi_loadu(&r[j0])), dq = V(sub_epi32)(vq, vi_loadu(&q[j0]));
			vi_t dd = V(abs_epi32)(V(sub_epi32)(dr, dq)), dg, sc, sp;
			vf_t lin, lg, pen, x;
#if VEC == 16
			m = vi_gt(dq, zero) & ~vi_gt(dq, vdq) & vi_gt(dr, zero) & ~vi_gt(dd, vbw);
#else
			vi_t ok = vi_and(V(cmpgt_epi32)(dq, zero), V(cmpgt_epi32)(dr, zero));
			ok = _mm256_andnot_si256(_mm256_or_si256(V(cmpgt_epi32)(dq, vdq), V(cmpgt_epi32)(dd, vbw)), ok);
			m = _mm256_movemask_ps(vf_cast(ok));
#endif
			if (j0 < st) m &= VALL << (st - j0) & VALL;
			if (m == 0) continue;
			dg = V(min_epi32)(dr, dq);
			sp = vi_loadu(&w[j0]);
			sc = V(min_epi32)(sp, dg);
			lin = V(add_ps)(V(mul_ps)(pg, V(cvtepi32_ps)(dd)), V(mul_ps)(ps, V(cvtepi32_ps)(dg)));
			// mg_log2(dd + 1)
			{
				vi_t z = vi_cast(V(cvtepi32_ps)(V(add_epi32)(dd, one)));
				lg = V(cvtepi32_ps)(V(sub_epi32)(vi_and(V(srli_epi32)(z, 23), eb), e0));
				x = vf_cast(V(add_epi32)(vi_and(z, ma), mb));
				lg = V(add_ps)(lg, V(sub_ps)(V(mul_ps)(V(add_ps)(V(mul_ps)(c2, x), c1), x), c0));
			}
#if VEC == 16
			{
				uint32_t gap = vi_gt(dd, zero), pos = gap | vi_gt(dg, sp);
				lg = vf_cast(vi_keep(gap, vi_cast(lg)));
				pen = V(add_ps)(lin, V(mul_ps)(half, lg));
				if (is_cdna) pen = vf_sel(pen, V(min_ps)(lin, lg), vi_gt(dr, dq));
				sc = V(sub_epi32)(sc, vi_keep(pos, V(cvttps_epi32)(pen)));
			}
#else
			{
				vi_t gap = V(cmpgt_epi32)(dd, zero), pos = _mm256_or_si256(gap, V(cmpgt_epi32)(dg, sp));
				lg = _mm256_and_ps(lg, vf_cast(gap));
				pen = V(add_ps)(lin, V(mul_ps)(half, lg));
				if (is_cdna) pen = _mm256_blendv_ps(pen, V(min_ps)(lin, lg), vf_cast(V(cmpgt_epi32)(dr, dq)));
				sc = V(sub_epi32)(sc, vi_and(pos, V(cvttps_epi32)(pen)));
			}
#endif
			sc = V(add_epi32)(sc, vi_loadu(&f[j0]));
			vi_storeu(s, sc);
			do { // in the same order as one by one
				int k = 31 - __builtin_clz(m);
				int64_t jk = j0 + k;
				m ^= 1U<<k;
				if (s[k] > max_f) {
					max_f = s[k], max_j = jk;
					if (n_skip > 0) --n_skip;
				} else if (t[jk] == (int32_t)i) {
					if (++n_skip > max_skip) { end_j = jk; goto end_i; }
				}
				if (p[jk] >= 0) t[p[jk]] = i;
			} while (m);
		}
		end_j = st - 1;
end_i:
		if (max_ii < 0 || a[i].x - a[max_ii].x > (int64_t)max_dist_x) {
			int32_t max = INT32_MIN;
			max_ii = -1;
			for (j = i - 1; j >= st; --j)
				if (max < f[j]) max = f[j], max_ii = j;
		}
		if (max_ii >= 0 && max_ii < end_j) {
			int32_t dr = r[i] - r[max_ii], dq = q[i] - q[max_ii], dd = dr > dq? dr - dq : dq - dr;
			if (dq > 0 && dq <= max_dq && dr != 0 && dd <= bw) {
				int32_t dg = dr < dq? dr : dq, tmp = w[max_ii] < dg? w[max_ii] : dg;
				if (dd || dg > w[max_ii]) {
					float lin = chn_pen_gap * (float)dd + chn_pen_skip * (float)dg, lg = dd >= 1? mg_log2(dd + 1) : 0.0f;
					tmp -= is_cdna && dr > dq? (int)(lin < lg? lin : lg) : (int)(lin + .5f * lg);
				}
				if (max_f < tmp + f[max_ii])
					max_f = tmp + f[max_ii], max_j = max_ii;
			}
		}
		f[i] = max_f, p[i] = max_j;
		v[i] = max_j >= 0 && v[max_j] > max_f? v[max_j] : max_f;
		if (max_ii < 0 || (a[i].x - a[max_ii].x <= (int64_t)max_dist_x && f[max_ii] < f[i]))
			max_ii = i;
	}
	memcpy(f0, f, n * 4);
	kfree(km, mem);
}
