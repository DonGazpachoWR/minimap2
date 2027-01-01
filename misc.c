#include <stdlib.h>
#include "mmpriv.h"

int mm_verbose = 1;
int mm_dbg_flag = 0;
double mm_realtime0;

#if defined(WIN32) || defined(_WIN32)
#include <windows.h>

struct timezone
{
  __int32  tz_minuteswest; /* minutes W of Greenwich */
  int  tz_dsttime;     /* type of dst correction */
};

/*
 * gettimeofday.c
 *    Win32 gettimeofday() replacement
 *    taken from PostgreSQL, according to
 *    https://stackoverflow.com/questions/1676036/what-should-i-use-to-replace-gettimeofday-on-windows
 *
 * src/port/gettimeofday.c
 *
 * Copyright (c) 2003 SRA, Inc.
 * Copyright (c) 2003 SKC, Inc.
 *
 * Permission to use, copy, modify, and distribute this software and
 * its documentation for any purpose, without fee, and without a
 * written agreement is hereby granted, provided that the above
 * copyright notice and this paragraph and the following two
 * paragraphs appear in all copies.
 *
 * IN NO EVENT SHALL THE AUTHOR BE LIABLE TO ANY PARTY FOR DIRECT,
 * INDIRECT, SPECIAL, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, INCLUDING
 * LOST PROFITS, ARISING OUT OF THE USE OF THIS SOFTWARE AND ITS
 * DOCUMENTATION, EVEN IF THE UNIVERSITY OF CALIFORNIA HAS BEEN ADVISED
 * OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * THE AUTHOR SPECIFICALLY DISCLAIMS ANY WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE.  THE SOFTWARE PROVIDED HEREUNDER IS ON AN "AS
 * IS" BASIS, AND THE AUTHOR HAS NO OBLIGATIONS TO PROVIDE MAINTENANCE,
 * SUPPORT, UPDATES, ENHANCEMENTS, OR MODIFICATIONS.
 */

/* FILETIME of Jan 1 1970 00:00:00. */
static const unsigned __int64 epoch = ((unsigned __int64) 116444736000000000ULL);

/*
 * timezone information is stored outside the kernel so tzp isn't used anymore.
 *
 * Note: this function is not for Win32 high precision timing purpose. See
 * elapsed_time().
 */
int gettimeofday(struct timeval * tp, struct timezone *tzp)
{
    FILETIME    file_time;
    SYSTEMTIME  system_time;
    ULARGE_INTEGER ularge;

    GetSystemTime(&system_time);
    SystemTimeToFileTime(&system_time, &file_time);
    ularge.LowPart = file_time.dwLowDateTime;
    ularge.HighPart = file_time.dwHighDateTime;

    tp->tv_sec = (long) ((ularge.QuadPart - epoch) / 10000000L);
    tp->tv_usec = (long) (system_time.wMilliseconds * 1000);

    return 0;
}

// taken from https://stackoverflow.com/questions/5272470/c-get-cpu-usage-on-linux-and-windows
double cputime()
{
	HANDLE hProcess = GetCurrentProcess();
	FILETIME ftCreation, ftExit, ftKernel, ftUser;
	SYSTEMTIME stKernel;
	SYSTEMTIME stUser;

	GetProcessTimes(hProcess, &ftCreation, &ftExit, &ftKernel, &ftUser);
	FileTimeToSystemTime(&ftKernel, &stKernel);
	FileTimeToSystemTime(&ftUser, &stUser);

	double kernelModeTime = ((stKernel.wHour * 60.) + stKernel.wMinute * 60.) + stKernel.wSecond * 1. + stKernel.wMilliseconds / 1000.;
	double userModeTime = ((stUser.wHour * 60.) + stUser.wMinute * 60.) + stUser.wSecond * 1. + stUser.wMilliseconds / 1000.;

	return kernelModeTime + userModeTime;
}

long peakrss(void) { return 0; }
#else
#include <sys/resource.h>
#include <sys/time.h>

double cputime(void)
{
	struct rusage r;
	getrusage(RUSAGE_SELF, &r);
	return r.ru_utime.tv_sec + r.ru_stime.tv_sec + 1e-6 * (r.ru_utime.tv_usec + r.ru_stime.tv_usec);
}

long peakrss(void)
{
	struct rusage r;
	getrusage(RUSAGE_SELF, &r);
#ifdef __linux__
	return r.ru_maxrss * 1024;
#else
	return r.ru_maxrss;
#endif
}

#endif /* WIN32 || _WIN32 */

double realtime(void)
{
	struct timeval tp;
	gettimeofday(&tp, NULL);
	return tp.tv_sec + tp.tv_usec * 1e-6;
}

void mm_err_puts(const char *str)
{
	int ret;
	ret = puts(str);
	if (ret == EOF) {
		perror("[ERROR] failed to write the results");
		exit(EXIT_FAILURE);
	}
}

void mm_err_fwrite(const void *p, size_t size, size_t nitems, FILE *fp)
{
	int ret;
	ret = fwrite(p, size, nitems, fp);
	if (ret == EOF) {
		perror("[ERROR] failed to write data");
		exit(EXIT_FAILURE);
	}
}

void mm_err_fread(void *p, size_t size, size_t nitems, FILE *fp)
{
	int ret;
	ret = fread(p, size, nitems, fp);
	if (ret == EOF) {
		perror("[ERROR] failed to read data");
		exit(EXIT_FAILURE);
	}
}

#include "ksort.h"

#ifdef __SSE2__
#include <emmintrin.h>

/* Radix sort with the same output as that of ksort.h, which is not stable: the order of elements with the same key
 * depends on how they are moved. It differs in that (1) levels where all the keys have the same byte are skipped, as
 * they move nothing, and (2) small buckets are sorted by rank, without branches. Like the insertion sort, this is stable. */
typedef struct { mm128_t *b, *e; } rsbucket_128x_t;

static void rs_insertsort_128x(mm128_t *beg, mm128_t *end)
{
	mm128_t *i, *j;
	for (i = beg + 1; i < end; ++i)
		if (i->x < (i - 1)->x) {
			mm128_t tmp = *i;
			for (j = i; j > beg && tmp.x < (j - 1)->x; --j)
				*j = *(j - 1);
			*j = tmp;
		}
}

static void rs_ranksort_128x(mm128_t *beg, int n, int n_bits) // the keys only differ in the lowest _n_bits_, 24 or fewer
{
	int32_t key[RS_MIN_SIZE + 4], i, j;
	mm128_t tmp[RS_MIN_SIZE];
	for (i = 0; i < n; ++i) // the index makes the keys unique
		key[i] = (int32_t)(beg[i].x & ((1U<<n_bits) - 1)) << 6 | i, tmp[i] = beg[i];
	for (; i & 3; ++i) key[i] = INT32_MAX;
	for (i = 0; i < n; ++i) {
		__m128i c = _mm_setzero_si128(), k = _mm_set1_epi32(key[i]);
		for (j = 0; j < n; j += 4)
			c = _mm_sub_epi32(c, _mm_cmpgt_epi32(k, _mm_loadu_si128((__m128i*)&key[j])));
		c = _mm_add_epi32(c, _mm_srli_si128(c, 8));
		c = _mm_add_epi32(c, _mm_srli_si128(c, 4));
		beg[_mm_cvtsi128_si32(c)] = tmp[i];
	}
}

static void rs_sort_128x(mm128_t *beg, mm128_t *end, int s)
{
	mm128_t *i;
	rsbucket_128x_t *k, b[256], *be = b + 256;
	uint64_t diff = 0;
	for (i = beg; i != end; ++i) diff |= i->x ^ beg->x;
	if (diff == 0) return;
	while ((diff>>s & 255) == 0) s -= 8;
	for (k = b; k != be; ++k) k->b = k->e = beg;
	for (i = beg; i != end; ++i) ++b[i->x>>s&255].e;
	for (k = b + 1; k != be; ++k)
		k->e += (k-1)->e - beg, k->b = (k-1)->e;
	for (k = b; k != be;) {
		if (k->b != k->e) {
			rsbucket_128x_t *l;
			if ((l = b + (k->b->x>>s&255)) != k) {
				mm128_t tmp = *k->b, swap;
				do {
					swap = tmp; tmp = *l->b; *l->b++ = swap;
					l = b + (tmp.x>>s&255);
				} while (l != k);
				*k->b++ = tmp;
			} else ++k->b;
		} else ++k;
	}
	if (s == 0) return;
	for (b->b = beg, k = b + 1; k != be; ++k) k->b = (k-1)->e;
	for (k = b; k != be; ++k) {
		if (k->e - k->b > RS_MIN_SIZE) rs_sort_128x(k->b, k->e, s - 8);
		else if (k->e - k->b > 4 && s <= 24) rs_ranksort_128x(k->b, k->e - k->b, s);
		else if (k->e - k->b > 1) rs_insertsort_128x(k->b, k->e);
	}
}

void radix_sort_128x(mm128_t *beg, mm128_t *end)
{
	if (end - beg <= RS_MIN_SIZE) rs_insertsort_128x(beg, end);
	else rs_sort_128x(beg, end, 56);
}
#else
#define sort_key_128x(a) ((a).x)
KRADIX_SORT_INIT(128x, mm128_t, sort_key_128x, 8) 
#endif

#define sort_key_64(x) (x)
KRADIX_SORT_INIT(64, uint64_t, sort_key_64, 8)

KSORT_INIT_GENERIC(uint32_t)
KSORT_INIT_GENERIC(uint64_t)
