// CPU W4A32/W8A32. Rows of 16 outputs share an interleaved code and
// scale layout. K must be divisible by 128, N by 16. M is unrestricted.
#include <bit>
#include <cmath>
#include <cstdint>
#if defined(__AVX512F__) && !defined(PORTABLE)
#include <immintrin.h>

// Each thread decodes a 128 x (16*V) panel once, for all M rows.
// Keep R*V partial sums live across the inner loop in K order.
template<int R, int V>
static inline void update(const float* x, const __m512* panel, float* y,
                          int n, int k, bool first) {
    __m512 sums[R][V];
    #pragma GCC unroll 8
    for (int i=0; i<R; ++i) {
        #pragma GCC unroll 4
        for (int v=0; v<V; ++v)
            sums[i][v] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(y+i*n+16*v);
    }
    #pragma GCC unroll 1
    for (int j=0; j<128; ++j) {
        #pragma GCC unroll 8
        for (int i=0; i<R; ++i) {
            __m512 a = _mm512_set1_ps(x[i*k+j]);
            #pragma GCC unroll 4
            for (int v=0; v<V; ++v)
                sums[i][v] = _mm512_fmadd_ps(a, panel[j*V+v], sums[i][v]);
        }
    }
    #pragma GCC unroll 8
    for (int i=0; i<R; ++i) {
        #pragma GCC unroll 4
        for (int v=0; v<V; ++v)
            _mm512_storeu_ps(y+i*n+16*v, sums[i][v]);
    }
}

template<int bits,int V,int R>
static void blocks(const float* x, const uint8_t* weights, const uint16_t* scale,
                   float* y, int m, int n, int k) {
    constexpr int group = bits==4 ? 32 : 128;
    constexpr int stride = 8/bits;
    #pragma omp parallel for schedule(static)
    for (int o=0; o<n; o+=16*V) {
        alignas(64) __m512 panel[128*V];
        for (int b=0; b<k; b+=128) {
            for (int v=0; v<V; ++v) {
                auto c = weights+(o+16*v)*(k/stride)+16*(b/stride);
                auto s = scale+(o+16*v)*(k/group)+16*(b/group);
                for (int g=0; g<128; g+=group) {
                    auto sc = _mm512_cvtph_ps(_mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(s+16*(g/group))));
                    for (int j=g; j<g+group; j+=stride) {
                        auto p = c+16*(j/stride);
                        if (b+j+16*stride<k && (j/stride)%4==0)
                            _mm_prefetch(reinterpret_cast<const char*>(p+256),_MM_HINT_T0);
                        auto q = _mm512_cvtepi8_epi32(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(p)));
                        if constexpr (bits==4) {
                            auto hi = _mm512_srai_epi32(q,4);
                            panel[(j+1)*V+v] = _mm512_mul_ps(sc,_mm512_cvtepi32_ps(hi));
                            q = _mm512_srai_epi32(_mm512_slli_epi32(q,28),28);
                        }
                        panel[j*V+v] = _mm512_mul_ps(sc,_mm512_cvtepi32_ps(q));
                    }
                }
            }
            int r=0;
            for (; r+R<=m; r+=R)
                update<R,V>(x+r*k+b,panel,y+r*n+o,n,k,b==0);
            if (r+6<=m) {
                update<6,V>(x+r*k+b,panel,y+r*n+o,n,k,b==0);
                r+=6;
            }
            for (; r+2<=m; r+=2)
                update<2,V>(x+r*k+b,panel,y+r*n+o,n,k,b==0);
            if (r<m) update<1,V>(x+r*k+b,panel,y+r*n+o,n,k,b==0);
        }
    }
}

template<int bits>
static void product(const float* x, const uint8_t* c, const uint16_t* s,
                    float* y, int m, int n, int k) {
    if (n%32==0) blocks<bits,2,8>(x,c,s,y,m,n,k);
    else blocks<bits,1,8>(x,c,s,y,m,n,k);
}
#else
// Decode IEEE binary16 without requiring native half arithmetic.
static float half_value(uint16_t h) {
    int exp = (h>>10)&31;
    uint32_t mant = h&1023;
    if (!exp) return std::ldexp(float(mant)*(h&32768 ? -1.f : 1.f),-24);
    return std::bit_cast<float>((uint32_t(h&32768)<<16) |
        (uint32_t(exp==31 ? 255 : exp+112)<<23) | (mant<<13));
}
template<int bits>
static void product(const float* x, const uint8_t* c, const uint16_t* s,
                    float* y, int m, int n, int k) {
    constexpr int group=bits==4 ? 32 : 128;
    constexpr int stride=8/bits;
    #pragma omp parallel for schedule(static)
    for (int o=0; o<n; o+=16) {
        float panel[group][16];
        for (int b=0; b<k; b+=group) {
            for (int a=0; a<16; ++a) {
                float sc=half_value(s[o*(k/group)+16*(b/group)+a]);
                for (int j=0; j<group; ++j) {
                    int q=c[o*(k/stride)+16*((b+j)/stride)+a];
                    if constexpr (bits==4) q=(q>>(4*(j%2)))&15;
                    if (q>=(1<<(bits-1))) q-=1<<bits;
                    panel[j][a]=sc*q;
                }
            }
            for (int r=0; r<m; ++r) {
                float acc[16]={};
                if (b) for (int a=0; a<16; ++a) acc[a]=y[r*n+o+a];
                for (int j=0; j<group; ++j) {
                    #pragma omp simd
                    for (int a=0; a<16; ++a) acc[a]+=x[r*k+b+j]*panel[j][a];
                }
                for (int a=0; a<16; ++a) y[r*n+o+a]=acc[a];
            }
        }
    }
}
#endif
extern "C" void packed(const float *x, const uint8_t *c, const uint16_t *s,
                       float *y, int m, int n, int k, int bits) {
    if(bits==4)product<4>(x,c,s,y,m,n,k);
    else product<8>(x,c,s,y,m,n,k);
}
// Sylvester order butterflies, normalization once per 128 floats.
#include <cstring>
static inline void transform(float *p){
    for(int h=1;h<128;h*=2)
        for(int a=0;a<128;a+=2*h){
            #pragma omp simd
            for(int j=0;j<h;j++){
                float x=p[a+j],y=p[a+j+h];
                p[a+j]=x+y;p[a+j+h]=x-y;
            }
        }
    for(int j=0;j<128;++j) p[j]*=0.08838834764831844f;
}
extern "C" void fwht(float *p,int blocks){
    #pragma omp parallel for schedule(static)
    for(int i=0;i<blocks;i++)transform(p+128*i);
}
extern "C" void rotated(float *x,const uint8_t *c,const uint16_t *s,float *y,int m,int n,int k){
    fwht(x,m*k/128);
    product<4>(x,c,s,y,m,n,k);
}
