// Stage 2: independent seed training, synchronous frozen-weight inference.
// No hard controller decisions enter either training objective.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int Seeds=5, L=16, V=8, K=16, Mask=8, D=16;
constexpr int N1Train=2048, N1Test=512, N2Train=4096, N2Test=1024;
constexpr int E1=40, E2=24, Batch=32;
constexpr float Pi=3.14159265358979323846f, Eps=0.01f;
constexpr float Hi=0.12f, Lo=-0.12f, DeltaNoise=0.04f;
static_assert(Hi-Lo>2*DeltaNoise);
using Tokens=std::array<int,L>;
using Vec=std::array<float,D>;
using Rng=std::mt19937;

double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
float uniform(Rng& r) { return static_cast<float>(r() >> 8)*0x1p-24f; }
int integer(Rng& r,int n) { return static_cast<int>(r()%static_cast<unsigned>(n)); }
float normal(Rng& r) { return std::sqrt(-2*std::log(std::max(uniform(r),0x1p-24f)))*std::cos(2*Pi*uniform(r)); }
uint64_t hash_add(uint64_t h,uint32_t x) { return (h^x)*1099511628211ULL; }
std::string hex64(uint64_t x) { std::ostringstream s; s<<std::hex<<std::setw(16)<<std::setfill('0')<<x; return s.str(); }

// Row-major dense layers. Explicit 512-bit dot products and vectorized outer
// products; each seed has a private optimizer and deterministic accumulation.
float dot(const float* x,const float* y,int n) {
    __m512 sum=_mm512_setzero_ps(); int i=0;
    for (;i+16<=n;i+=16) sum=_mm512_add_ps(sum,_mm512_mul_ps(_mm512_loadu_ps(x+i),_mm512_loadu_ps(y+i)));
    float s=_mm512_reduce_add_ps(sum);
    for (;i<n;++i) s+=x[i]*y[i];
    return s;
}
struct Layer { int in,out; size_t offset; size_t size() const { return static_cast<size_t>(out)*(in+1); } };
struct Net {
    std::vector<float> w,g,m,v;
    uint64_t train_macs=0;
    int steps=0;
    Layer add(int in,int out,Rng& rng) {
        Layer l{in,out,w.size()}; w.resize(w.size()+l.size());
        float scale=std::sqrt(6.0f/(in+out));
        for(int j=0;j<out;++j) for(int i=0;i<in;++i) w[l.offset+j*in+i]=(2*uniform(rng)-1)*scale;
        return l;
    }
    void init() { g.resize(w.size()); m.resize(w.size()); v.resize(w.size()); }
    void forward(Layer l,const float* x,float* y) const {
        const float* p=w.data()+l.offset;
        for(int j=0;j<l.out;++j) y[j]=dot(p+j*l.in,x,l.in)+p[l.in*l.out+j];
    }
    void linear(Layer l,const float* x,float* y) const {
        const float* p=w.data()+l.offset;
        for(int j=0;j<l.out;++j) y[j]=dot(p+j*l.in,x,l.in);
    }
    void backward(Layer l,const float* x,const float* dy,float* dx,bool gradient=true) {
        std::fill(dx,dx+l.in,0.0f);
        const float* p=w.data()+l.offset; float* pg=g.data()+l.offset;
        for(int j=0;j<l.out;++j) {
            const float e=dy[j]; const float* row=p+j*l.in;
            if(gradient) {
                float* gr=pg+j*l.in;
                #pragma omp simd
                for(int i=0;i<l.in;++i) gr[i]+=e*x[i];
                pg[l.in*l.out+j]+=e;
            }
            #pragma omp simd
            for(int i=0;i<l.in;++i) dx[i]+=e*row[i];
        }
        train_macs+=static_cast<uint64_t>(l.in)*l.out*(gradient?2:1);
    }
    void update(float lr,int batch) {
        ++steps; float a=1-std::pow(0.9f,static_cast<float>(steps)), b=1-std::pow(0.999f,static_cast<float>(steps));
        #pragma omp simd
        for(size_t i=0;i<w.size();++i) {
            float z=g[i]/batch; m[i]=0.9f*m[i]+0.1f*z; v[i]=0.999f*v[i]+0.001f*z*z;
            w[i]-=lr*(m[i]/a/(std::sqrt(v[i]/b)+1e-8f)+0.01f*w[i]); g[i]=0;
        }
    }
    std::string fingerprint() const { uint64_t h=1469598103934665603ULL; for(float f:w) h=hash_add(h,std::bit_cast<uint32_t>(f)); return hex64(h); }
    size_t bytes() const { return 4*(w.capacity()+g.capacity()+m.capacity()+v.capacity()); }
};
float silu(float x,float& derivative) {
    float s=1/(1+std::exp(-x)); derivative=s*(1+x*(1-s)); return x*s;
}
float lr_at(int step,int total,float peak) { return peak*(0.05f+0.95f*0.5f*(1+std::cos(Pi*step/total))); }

struct Discrete { Tokens y; std::array<int,4> parity; };
int mod8(int v) { return (v%8+8)%8; }
int rank_of(int p) { return (p%4)*4+p/4; }
Discrete discrete_sample(Rng& r) {
    Discrete a{};
    for(int g=0;g<4;++g) {
        int i=4*g; a.y[i]=integer(r,V);
        a.y[i+1]=mod8(a.y[i]+integer(r,3)-1);
        a.y[i+2]=mod8(a.y[i+1]+integer(r,3)-1);
    }
    for(int g=0;g<4;++g) {
        int i=4*g,n=4*((g+1)%4);
        a.y[i+3]=mod8(a.y[i+1]+a.y[n+2]);
        a.parity[g]=(a.y[i+1]+a.y[i+2]+a.y[n])%2;
    }
    return a;
}
std::string key(const Discrete& a) { std::string s; for(int x:a.y) s+=static_cast<char>('0'+x); return s; }
struct Row { std::array<int,3> p; int mod,rhs; std::array<int,3> signs; };
std::array<Row,8> rows(const Discrete& a) {
    std::array<Row,8> r{};
    for(int g=0;g<4;++g) {
        int i=4*g,n=4*((g+1)%4);
        r[2*g]={{i+1,n+2,i+3},8,0,{1,1,-1}};
        r[2*g+1]={{i+1,n,i+2},2,a.parity[g],{1,1,1}};
    }
    return r;
}
bool complete(const Row& r,const Tokens& x) { for(int p:r.p) if(x[p]==Mask) return false; return true; }
bool satisfied(const Row& r,const Tokens& x) {
    if(!complete(r,x)) return false;
    int s=0; for(int j=0;j<3;++j) s+=r.signs[j]*x[r.p[j]];
    return (s-r.rhs)%r.mod==0;
}
constexpr int NI=160,NH=128,PH=32;
struct DCache { std::array<float,NI> in{}; std::array<float,NH> h{}, dh{}; std::array<std::array<float,PH>,L> p{},dp{}; };
struct Denoiser {
    Net net; Layer trunk; std::array<Layer,L> head{},out{};
    explicit Denoiser(Rng& r) : trunk(net.add(NI,NH,r)) {
        // Twelve generated positions only. The four visible anchors are immutable.
        for(int p=0;p<L;++p) if(p%4) { head[p]=net.add(NH,PH,r); out[p]=net.add(PH,V,r); }
        net.init();
    }
    void context(const Tokens& x,const std::array<int,4>& parity,DCache& c) const {
        c.in.fill(0); for(int p=0;p<L;++p) c.in[p*9+x[p]]=1;
        for(int i=0;i<4;++i) c.in[144+2*i+parity[i]]=1;
        net.forward(trunk,c.in.data(),c.h.data());
        for(int i=0;i<NH;++i) c.h[i]=silu(c.h[i],c.dh[i]);
    }
    void predict(int p,DCache& c,std::array<float,V>& logits) const {
        net.forward(head[p],c.h.data(),c.p[p].data());
        for(int i=0;i<PH;++i) c.p[p][i]=silu(c.p[p][i],c.dp[p][i]);
        net.forward(out[p],c.p[p].data(),logits.data());
        float largest=*std::max_element(logits.begin(),logits.end()), total=0;
        for(float& v:logits) { v=std::exp(v-largest); total+=v; }
        for(float& v:logits) v/=total;
    }
    double train(const Discrete& a,Rng& r) {
        Tokens x=a.y; float rate=0.15f+0.85f*uniform(r); int n=0;
        for(int p=0;p<L;++p) if(p%4 && uniform(r)<rate) { x[p]=Mask; ++n; }
        if(!n) { x[1]=Mask; n=1; }
        DCache c; context(x,a.parity,c); std::array<float,NH> dh{},dx{}; double loss=0;
        net.train_macs+=static_cast<uint64_t>(NI)*NH;
        for(int p=0;p<L;++p) if(x[p]==Mask) {
            std::array<float,V> prob{}; predict(p,c,prob);
            loss-=std::log(std::max(1e-20f,prob[a.y[p]])); prob[a.y[p]]-=1;
            for(float& f:prob) f/=n;
            std::array<float,PH> dp{};
            net.train_macs+=NH*PH+PH*V;
            net.backward(out[p],c.p[p].data(),prob.data(),dp.data());
            for(int i=0;i<PH;++i) dp[i]*=c.dp[p][i];
            net.backward(head[p],c.h.data(),dp.data(),dx.data());
            for(int i=0;i<NH;++i) dh[i]+=dx[i];
        }
        for(int i=0;i<NH;++i) dh[i]*=c.dh[i];
        std::array<float,NI> unused{}; net.backward(trunk,c.in.data(),dh.data(),unused.data());
        return loss/n;
    }
};
// Mode 0 naive, 1 unranked remask, 2 shared confidence verifier,
// 3 full dense, 4 matched random reset, 5 full sparse.
struct Scan {
    Tokens x{},timer{},previous{}; std::array<bool,L> latch{};
    std::array<unsigned,L> banned{}; std::array<int,L> parent_key{};
    bool operator==(const Scan&) const = default;
};
struct Decode {
    int violations=0, exact=0, wrong=0, flips=0, latch_flips=0, resets=0, evals=0, released=0;
    std::array<int,K> budget{}; std::array<Scan,K> states{};
    Tokens final{};
};
int owner(const Row& row) { return *std::max_element(row.p.begin(),row.p.end(),[](int a,int b){return rank_of(a)<rank_of(b);}); }
int parent_signature(int p,const Tokens& x,const std::array<Row,8>& rr) {
    int sig=0;
    for(const auto& r:rr) if(owner(r)==p) for(int q:r.p) if(q!=p) sig=9*sig+x[q];
    return sig;
}
bool dependencies_valid(int p,const Scan& s,const std::array<Row,8>& rr) {
    if(s.x[p]==Mask) return false;
    for(const auto& r:rr) if(owner(r)==p) {
        for(int q:r.p) if(q!=p && (s.x[q]==Mask || !s.latch[q])) return false;
        if(!satisfied(r,s.x)) return false;
    }
    return true;
}
Decode decode(const Denoiser& model,const Discrete& a,int mode,uint32_t seed,const std::array<int,K>& matched={}) {
    const bool full=mode==3 || mode==5, sparse=mode==5, random=mode==4;
    const bool relay=full || random;
    const auto rr=rows(a); Scan s; s.x.fill(Mask); s.previous.fill(Mask); s.parent_key.fill(-1);
    for(int p=0;p<L;p+=4) { s.x[p]=a.y[p]; s.latch[p]=true; }
    Decode result; Rng rng(seed);
    for(int tick=0;tick<K;++tick) {
        const Scan old=s; Scan next=old; DCache c; model.context(old.x,a.parity,c);
        std::array<std::array<float,V>,L> probs{}; Tokens proposal{}; std::array<float,L> confidence{},signal{};
        std::array<bool,L> held{};
        for(int p=0;p<L;++p) if(p%4) {
            int sig=parent_signature(p,old.x,rr);
            if(sig!=old.parent_key[p]) { next.banned[p]=0; next.parent_key[p]=sig; }
            held[p]=relay && old.latch[p] && dependencies_valid(p,old,rr);
            if(relay && !held[p]) next.latch[p]=false;
            if(!sparse || !held[p]) { model.predict(p,c,probs[p]); ++result.evals; }
            if(held[p]) { proposal[p]=old.x[p]; confidence[p]=1; continue; }
            auto& prob=probs[p]; int best=0; float best_score=-1;
            for(int j=0;j<V;++j) if(!(next.banned[p]&(1u<<j)) && prob[j]>best_score) { best=j; best_score=prob[j]; }
            if(best_score<0) { next.banned[p]=0; best=static_cast<int>(std::max_element(prob.begin(),prob.end())-prob.begin()); }
            proposal[p]=best; confidence[p]=prob[best];
            if(old.x[p]!=Mask) {
                float other=0; for(int j=0;j<V;++j) if(j!=old.x[p]) other=std::max(other,prob[j]);
                float sigma=std::sqrt(static_cast<float>(K-tick)/K);
                signal[p]=(prob[old.x[p]]-other)/sigma;
            }
        }
        std::vector<int> open; for(int p=0;p<L;++p) if(p%4 && old.x[p]==Mask) open.push_back(p);
        std::stable_sort(open.begin(),open.end(),[&](int p,int q){return confidence[p]>confidence[q];});
        int fill=tick==K-1?static_cast<int>(open.size()):std::min(2,static_cast<int>(open.size()));
        for(int j=0;j<fill;++j) next.x[open[j]]=proposal[open[j]];
        if(relay) for(int p=0;p<L;++p) if(p%4 && !held[p] && old.x[p]!=Mask) {
            if(signal[p]>=Hi && proposal[p]==old.x[p]) {
                next.timer[p]=old.previous[p]==old.x[p]?old.timer[p]+1:1; next.previous[p]=old.x[p];
            } else { next.timer[p]=0; next.previous[p]=Mask; }
            if(next.timer[p]>=2 && dependencies_valid(p,old,rr)) next.latch[p]=true;
        }
        // Independent row witnesses are evaluated on the private candidate in
        // every arm. Reset requests are synchronous, with rank and index ties.
        std::vector<int> requests;
        auto request=[&](int p){ if(p%4 && next.x[p]!=Mask && std::find(requests.begin(),requests.end(),p)==requests.end()) requests.push_back(p); };
        if(tick<K-1 && mode!=0) {
            if(full || mode==1) {
                for(const auto& row:rr) if(complete(row,next.x) && !satisfied(row,next.x)) {
                    int p=owner(row);
                    if(mode==1) for(int q:row.p) if(q%4 && confidence[q]<confidence[p]) p=q;
                    request(p);
                }
                if(full) std::stable_sort(requests.begin(),requests.end(),[](int p,int q){return rank_of(p)<rank_of(q);});
            }
            if(mode==1 || mode==2 || full) {
                for(int p=0;p<L;++p) if(p%4 && old.x[p]!=Mask && !held[p] && signal[p]<(full?Lo:0.0f)) request(p);
            }
            if(random) {
                for(int p=0;p<L;++p) if(p%4 && next.x[p]!=Mask) requests.push_back(p);
                std::shuffle(requests.begin(),requests.end(),rng);
            }
            int count=std::min(random?matched[tick]:2,static_cast<int>(requests.size()));
            if(random && count!=matched[tick]) throw std::runtime_error("unmatched reset count");
            for(int j=0;j<count;++j) {
                int p=requests[j];
                if(relay) next.banned[p]|=1u<<next.x[p];
                next.x[p]=Mask; next.latch[p]=false; next.timer[p]=0; next.previous[p]=Mask;
                ++result.resets; ++result.budget[tick];
            }
        }
        // A parent revocation invalidates dependent certificates in DAG order.
        if(relay) for(int r=4;r<16;++r) for(int p=0;p<L;++p) if(rank_of(p)==r && next.latch[p] && !dependencies_valid(p,next,rr)) {
            next.latch[p]=false; next.timer[p]=0; next.previous[p]=Mask;
        }
        for(int p=0;p<L;++p) {
            result.flips+=old.x[p]!=Mask && old.x[p]!=next.x[p];
            result.latch_flips+=old.latch[p]!=next.latch[p];
        }
        result.states[tick]=next; s=next;
    }
    for(const auto& row:rr) result.violations+=!satisfied(row,s.x);
    for(int p=0;p<L;++p) result.wrong+=s.x[p]!=a.y[p];
    result.exact=result.wrong==0; result.released=result.violations==0; result.final=s.x;
    return result;
}
struct DStats { uint64_t violations=0,exact=0,wrong=0,flips=0,latch_flips=0,resets=0,evals=0,released=0; };
void accumulate(DStats& s,const Decode& a) {
    s.violations+=a.violations; s.exact+=a.exact; s.wrong+=a.wrong; s.flips+=a.flips;
    s.latch_flips+=a.latch_flips; s.resets+=a.resets; s.evals+=a.evals; s.released+=a.released;
}
struct N1Result {
    std::array<DStats,6> arm{}; std::array<double,E1> loss{};
    size_t params=0,bytes=0; uint64_t macs=0; int parity_diff=0, budget_diff=0; std::string initial,final;
    double train_seconds=0,eval_seconds=0;
};
N1Result n1(int seed,const std::vector<Discrete>& train,const std::vector<Discrete>& test,bool train_only) {
    Rng rng(100001+seed); Denoiser model(rng); N1Result res; res.initial=model.net.fingerprint();
    auto time=Clock::now(); std::vector<int> order(train.size()); std::iota(order.begin(),order.end(),0);
    for(int epoch=0;epoch<E1;++epoch) {
        std::shuffle(order.begin(),order.end(),rng); double loss=0;
        for(size_t j=0;j<order.size();++j) {
            loss+=model.train(train[order[j]],rng);
            if((j+1)%Batch==0) model.net.update(lr_at(model.net.steps,E1*N1Train/Batch,0.002f),Batch);
        }
        res.loss[epoch]=loss/train.size();
    }
    res.train_seconds=elapsed(time); res.final=model.net.fingerprint(); res.params=model.net.w.size(); res.bytes=model.net.bytes()+sizeof(DCache); res.macs=model.net.train_macs;
    if(train_only) return res;
    time=Clock::now();
    for(size_t j=0;j<test.size();++j) {
        const auto& a=test[j]; uint32_t rs=static_cast<uint32_t>(900001+seed*10000+j);
        auto dense=decode(model,a,3,rs); auto sparse=decode(model,a,5,rs);
        res.parity_diff+=dense.states!=sparse.states || dense.final!=sparse.final || dense.budget!=sparse.budget;
        auto random=decode(model,a,4,rs,dense.budget); res.budget_diff+=random.budget!=dense.budget;
        for(int arm=0;arm<3;++arm) accumulate(res.arm[arm],decode(model,a,arm,rs));
        accumulate(res.arm[3],dense); accumulate(res.arm[4],random); accumulate(res.arm[5],sparse);
    }
    res.eval_seconds=elapsed(time); return res;
}

struct Pair { Vec z,y; };
struct Ring {
    Vec u{},v{};
    Ring() {
        for(int j=0;j<8;++j) { float a=2*Pi*j/8; u[2*j]=std::cos(a); u[2*j+1]=std::sin(a); v[2*j]=-std::sin(a); v[2*j+1]=std::cos(a); }
        for(int j=0;j<D;++j) { u[j]/=std::sqrt(8.0f); v[j]/=std::sqrt(8.0f); }
    }
    Vec project(const Vec& x) const {
        float a=dot(x.data(),u.data(),D), b=dot(x.data(),v.data(),D); Vec y{};
        for(int j=0;j<D;++j) y[j]=a*u[j]+b*v[j];
        return y;
    }
    Pair sample(Rng& r) const {
        Pair p; for(float& z:p.z) z=normal(r);
        float a=dot(p.z.data(),u.data(),D),b=dot(p.z.data(),v.data(),D);
        float theta=std::atan2(b,a), radius=std::sqrt(8.0f)*(1.0f+0.28f*std::tanh(2*(std::hypot(a,b)-1.2f)));
        for(int j=0;j<D;++j) p.y[j]=radius*(std::cos(theta)*u[j]+std::sin(theta)*v[j]);
        return p;
    }
};
std::string key(const Vec& x) {
    std::ostringstream s; s<<std::hex<<std::setfill('0');
    for(float f:x) s<<std::setw(8)<<std::bit_cast<uint32_t>(f);
    return s.str();
}
float jerk(float t) { return t*t*t*(10+t*(-15+6*t)); }
float jerk_prime(float t) { return 30*t*t*(1-t)*(1-t); }
constexpr int FI=32,FH=224;
struct FCache { std::array<float,FI> in{}; std::array<float,FH> h{},dh{},h2{},dh2{},residual{}; Vec y{}; };
struct Velocity {
    Net net; Layer a,b,c;
    explicit Velocity(Rng& r):a(net.add(FI,FH,r)),b(net.add(FH,FH,r)),c(net.add(FH,D,r)) { net.init(); }
    uint64_t forward_macs() const { return FI*FH+FH*FH+FH*D; }
    void forward(const Vec& x,float t,FCache& f,bool training=false) {
        f.in.fill(0); std::copy(x.begin(),x.end(),f.in.begin());
        f.in[D]=t; f.in[D+1]=t*t; f.in[D+2]=std::sin(Pi*t); f.in[D+3]=std::cos(Pi*t);
        net.forward(a,f.in.data(),f.h.data());
        for(int j=0;j<FH;++j) f.h[j]=silu(f.h[j],f.dh[j]);
        net.forward(b,f.h.data(),f.h2.data());
        for(int j=0;j<FH;++j) { f.h2[j]=silu(f.h2[j],f.dh2[j]); f.residual[j]=f.h[j]+f.h2[j]; }
        net.forward(c,f.residual.data(),f.y.data());
        if(training) net.train_macs+=forward_macs();
    }
    Vec backward(const FCache& f,const Vec& dy,bool gradient=true,bool count=true) {
        uint64_t previous=net.train_macs;
        std::array<float,FH> dh{},d2{},d1{}; std::array<float,FI> din{};
        net.backward(c,f.residual.data(),dy.data(),dh.data(),gradient);
        for(int j=0;j<FH;++j) d2[j]=dh[j]*f.dh2[j];
        net.backward(b,f.h.data(),d2.data(),d1.data(),gradient);
        for(int j=0;j<FH;++j) d1[j]=(d1[j]+dh[j])*f.dh[j];
        net.backward(a,f.in.data(),d1.data(),din.data(),gradient);
        if(!count) net.train_macs=previous;
        Vec result{}; std::copy_n(din.begin(),D,result.begin()); return result;
    }
    Vec jvp(const FCache& f,const Vec& direction) const {
        std::array<float,FI> d0{}; std::copy(direction.begin(),direction.end(),d0.begin());
        std::array<float,FH> d1{},d2{}; Vec result{};
        net.linear(a,d0.data(),d1.data());
        for(int j=0;j<FH;++j) d1[j]*=f.dh[j];
        net.linear(b,d1.data(),d2.data());
        for(int j=0;j<FH;++j) d2[j]=d1[j]+d2[j]*f.dh2[j];
        net.linear(c,d2.data(),result.data()); return result;
    }
};
Vec shifted(const Vec& x,const Vec& z,float s) { Vec y{}; for(int j=0;j<D;++j) y[j]=x[j]+s*z[j]; return y; }
float norm2(const Vec& x) { return dot(x.data(),x.data(),D); }
Vec probe(Rng& r) { Vec z{}; for(float& f:z) f=integer(r,2)?1.0f:-1.0f; return z; }
// Jz by centered directional finite difference; J^T z by the exact reverse
// derivative. Differentiate the squared discrepancy via two additional
// centered directional differences of parameter gradients (z fixed, q frozen).
struct CurlResult { double sq=0, fd_error=0, exact_sq=0; };
CurlResult curl(Velocity& net,const Vec& x,float t,const FCache& base,const Vec& z,float scale,bool training) {
    FCache plus,minus; net.forward(shifted(x,z,Eps),t,plus,training); net.forward(shifted(x,z,-Eps),t,minus,training);
    Vec vjp=net.backward(base,z,false,training), q{}, exact=net.jvp(base,z), err{}, real{};
    for(int j=0;j<D;++j) { float fd=(plus.y[j]-minus.y[j])/(2*Eps); q[j]=fd-vjp[j]; err[j]=fd-exact[j]; real[j]=exact[j]-vjp[j]; }
    CurlResult result{norm2(q),norm2(err),norm2(real)};
    if(training) {
        net.net.train_macs+=net.forward_macs(); // analytic JVP diagnostic
        Vec g{}; for(int j=0;j<D;++j) g[j]=scale*q[j]/(2*Eps);
        net.backward(plus,g); for(float& f:g) f=-f; net.backward(minus,g);
        net.forward(shifted(x,q,Eps),t,plus,true); net.forward(shifted(x,q,-Eps),t,minus,true);
        for(int j=0;j<D;++j) g[j]=-scale*z[j]/(2*Eps);
        net.backward(plus,g); for(float& f:g) f=-f; net.backward(minus,g);
    }
    return result;
}
struct GradientCheck { double jvp_relative=0, gradient_relative=0; };
GradientCheck check_curl_gradient() {
    Rng rng(921177); Velocity net(rng); Vec x{},z=probe(rng);
    for(float& f:x) f=normal(rng);
    FCache base; constexpr float time=0.37f; net.forward(x,time,base);
    CurlResult c=curl(net,x,time,base,z,2.0f/D,true);
    std::vector<size_t> indices(net.net.w.size()); std::iota(indices.begin(),indices.end(),0);
    std::partial_sort(indices.begin(),indices.begin()+16,indices.end(),[&](size_t a,size_t b){return std::abs(net.net.g[a])>std::abs(net.net.g[b]);});
    auto objective=[&]() {
        FCache f; net.forward(x,time,f);
        return curl(net,x,time,f,z,0,false).sq/D;
    };
    double err=0, ref=0;
    for(int j=0;j<16;++j) {
        size_t i=indices[j]; float original=net.net.w[i]; constexpr float h=0.002f;
        net.net.w[i]=original+h; double plus=objective();
        net.net.w[i]=original-h; double minus=objective(); net.net.w[i]=original;
        double fd=(plus-minus)/(2*h), delta=fd-net.net.g[i]; err+=delta*delta; ref+=fd*fd;
    }
    return {std::sqrt(c.fd_error/std::max(c.exact_sq,1e-20)),std::sqrt(err/std::max(ref,1e-20))};
}
struct FlowStats {
    double mse=0, w2=0, curvature=0, excess=0, curl_rms=0, fd_relative=0, radial_error=0, action=0;
    uint64_t guard_steps=0, nfe=0, diagnostic_nfe=0, guard_jvp=0;
};
struct FlowResult {
    std::array<double,E2> loss{},curl_loss{};
    std::array<FlowStats,2> eval{},null_eval{};
    size_t params=0,bytes=0; uint64_t macs=0,probes=0;
    double train_seconds=0,eval_seconds=0; std::string initial,final;
};
// Deterministic sliced 2-Wasserstein estimator. Sixteen coordinate axes,
// the two ring axes, and sixteen fixed unit random directions.
double sliced_w2(const std::vector<Vec>& actual,const std::vector<Pair>& test,const Ring& ring) {
    Rng rng(739421); double sum=0; std::vector<float> a(test.size()),b(test.size());
    for(int k=0;k<34;++k) {
        Vec d{};
        if(k<D) d[k]=1;
        else if(k==D) d=ring.u;
        else if(k==D+1) d=ring.v;
        else { for(float& f:d) f=normal(rng); float n=std::sqrt(norm2(d)); for(float& f:d) f/=n; }
        for(size_t j=0;j<test.size();++j) { a[j]=dot(actual[j].data(),d.data(),D); b[j]=dot(test[j].y.data(),d.data(),D); }
        std::sort(a.begin(),a.end()); std::sort(b.begin(),b.end());
        for(size_t j=0;j<a.size();++j) { double e=static_cast<double>(a[j])-b[j]; sum+=e*e; }
    }
    return std::sqrt(sum/(34*test.size()));
}
FlowStats flow_eval(Velocity& net,const std::vector<Pair>& test,const Ring& ring,int seed,int nfe,bool laminar,float beta) {
    FlowStats s; std::vector<Vec> endpoints; endpoints.reserve(test.size()); Rng rng(710000+seed);
    double curl_sq=0,fd_err=0,exact_sq=0;
    for(const auto& a:test) {
        Vec x=a.z, previous{},last_step{}; double path=0,curvature=0;
        for(int k=0;k<nfe;++k) {
            const Vec old=x; float t=static_cast<float>(k)/nfe, dt=1.0f/nfe;
            FCache f; net.forward(old,t,f); Vec velocity=f.y; ++s.nfe;
            if(k==nfe/2) { auto c=curl(net,old,t,f,probe(rng),0,false); curl_sq+=c.sq; fd_err+=c.fd_error; exact_sq+=c.exact_sq; s.diagnostic_nfe+=2; }
            if(laminar && k && norm2(previous)>1e-10f) {
                // Honeycomb axis is the preceding accepted displacement, frozen.
                float along=dot(velocity.data(),previous.data(),D)/norm2(previous); Vec transverse=shifted(velocity,previous,-along);
                for(int j=0;j<D;++j) velocity[j]-=beta*transverse[j];
                // Directional Reynolds-Orr guard: e^T S e = e^T J e.
                // The exact analytic JVP reuses cached smooth activations.
                float q=norm2(transverse);
                if(q>1e-10f) {
                    Vec jv=net.jvp(f,transverse); ++s.guard_jvp;
                    float growth=dot(transverse.data(),jv.data(),D)/q;
                    if(growth>0) {
                        float damp=(1-beta)*(1-1/(1+dt*growth));
                        velocity=shifted(velocity,transverse,-damp); ++s.guard_steps;
                    }
                }
            }
            Vec candidate=shifted(old,velocity,dt);
            if(laminar) {
                // Hone: damp toward the orthogonal projection onto the public
                // ring-coupling plane. No access to the sample's target/radius.
                Vec p=ring.project(candidate);
                for(int j=0;j<D;++j) candidate[j]+=0.25f*dt*(p[j]-candidate[j]);
            }
            Vec step=shifted(candidate,old,-1); double length=std::sqrt(norm2(step));
            if(k && length>1e-10 && norm2(last_step)>1e-20f) {
                double cosine=dot(step.data(),last_step.data(),D)/(length*std::sqrt(norm2(last_step)));
                curvature+=1-std::clamp(cosine,-1.0,1.0);
            }
            path+=length; s.action+=norm2(step)/dt; previous=step; last_step=step; x=candidate;
        }
        endpoints.push_back(x); s.mse+=norm2(shifted(x,a.y,-1))/D;
        s.curvature+=curvature/(nfe-1); s.excess+=path/std::max(1e-10f,std::sqrt(norm2(shifted(x,a.z,-1))))-1;
        s.radial_error+=norm2(shifted(x,ring.project(x),-1))/D;
    }
    double n=test.size(); s.mse/=n; s.curvature/=n; s.excess/=n; s.radial_error/=n; s.action/=n;
    s.curl_rms=std::sqrt(curl_sq/n); s.fd_relative=std::sqrt(fd_err/std::max(exact_sq,1e-20)); s.w2=sliced_w2(endpoints,test,ring);
    return s;
}
FlowResult n2(int seed,bool laminar,const std::vector<Pair>& train,const std::vector<Pair>& test,const Ring& ring,bool train_only) {
    Rng rng(200001+seed); Velocity model(rng); FlowResult res; res.initial=model.net.fingerprint();
    auto time=Clock::now(); std::vector<int> order(train.size()); std::iota(order.begin(),order.end(),0);
    const float lambda=laminar?0.002f:0.0f;
    for(int epoch=0;epoch<E2;++epoch) {
        std::shuffle(order.begin(),order.end(),rng); double loss=0,closs=0;
        for(size_t j=0;j<order.size();++j) {
            const auto& p=train[order[j]]; float t=uniform(rng), m=laminar?jerk(t):t, rate=laminar?jerk_prime(t):1.0f;
            Vec x{}, target{}; for(int i=0;i<D;++i) { x[i]=(1-m)*p.z[i]+m*p.y[i]; target[i]=rate*(p.y[i]-p.z[i]); }
            FCache f; model.forward(x,t,f,true); Vec err=shifted(f.y,target,-1), dy{}; loss+=norm2(err)/D;
            for(int i=0;i<D;++i) dy[i]=2*err[i]/D;
            model.backward(f,dy);
            // One out of eight randomized samples. Weight by 8 for the
            // stochastic full-objective estimator. Both arms execute it.
            if(j%8==0) { auto c=curl(model,x,t,f,probe(rng),2*8*lambda/D,true); closs+=c.sq/D; ++res.probes; }
            if((j+1)%Batch==0) model.net.update(lr_at(model.net.steps,E2*N2Train/Batch,0.0015f),Batch);
        }
        res.loss[epoch]=loss/train.size(); res.curl_loss[epoch]=closs/(train.size()/8);
    }
    res.train_seconds=elapsed(time); res.final=model.net.fingerprint();
    res.params=model.net.w.size(); res.bytes=model.net.bytes()+3*sizeof(FCache); res.macs=model.net.train_macs;
    if(train_only) return res;
    time=Clock::now();
    for(int k=0;k<2;++k) {
        int nfe=8*(k+1); res.eval[k]=flow_eval(model,test,ring,seed,nfe,laminar,0.20f);
        if(laminar) res.null_eval[k]=flow_eval(model,test,ring,seed,nfe,true,0.99f);
    }
    res.eval_seconds=elapsed(time); return res;
}

template<class T, size_t N> void array_json(std::ostream& o,const std::array<T,N>& a) {
    o<<'['; for(size_t j=0;j<N;++j) { if(j) o<<','; o<<a[j]; } o<<']';
}
void d_json(std::ostream& o,const DStats& a) {
    o<<"{\"violations\":"<<a.violations<<",\"exact\":"<<a.exact<<",\"wrong\":"<<a.wrong
     <<",\"flips\":"<<a.flips<<",\"latch_flips\":"<<a.latch_flips<<",\"resets\":"<<a.resets
     <<",\"evals\":"<<a.evals<<",\"released\":"<<a.released<<'}';
}
void f_json(std::ostream& o,const FlowStats& s) {
    o<<"{\"mse\":"<<s.mse<<",\"sliced_w2\":"<<s.w2<<",\"curvature\":"<<s.curvature<<",\"excess\":"<<s.excess
     <<",\"curl_rms\":"<<s.curl_rms<<",\"fd_relative\":"<<s.fd_relative<<",\"plane_mse\":"<<s.radial_error
     <<",\"action\":"<<s.action<<",\"guard_steps\":"<<s.guard_steps<<",\"nfe\":"<<s.nfe
     <<",\"diagnostic_nfe\":"<<s.diagnostic_nfe<<",\"guard_jvp\":"<<s.guard_jvp<<'}';
}
void n1_json(std::ostream& o,const N1Result& r) {
    o<<"{\"params\":"<<r.params<<",\"working_bytes\":"<<r.bytes<<",\"train_macs\":"<<r.macs
     <<",\"initial\":\""<<r.initial<<"\",\"final\":\""<<r.final<<"\",\"parity_diff\":"<<r.parity_diff<<",\"budget_diff\":"<<r.budget_diff<<",\"loss\":";
    array_json(o,r.loss); o<<",\"arms\":[";
    for(size_t j=0;j<r.arm.size();++j) { if(j) o<<','; d_json(o,r.arm[j]); } o<<"]}";
}
void n2_json(std::ostream& o,const FlowResult& r,bool laminar) {
    o<<"{\"params\":"<<r.params<<",\"working_bytes\":"<<r.bytes<<",\"train_macs\":"<<r.macs
     <<",\"probes\":"<<r.probes<<",\"initial\":\""<<r.initial<<"\",\"final\":\""<<r.final<<"\",\"loss\":";
    array_json(o,r.loss); o<<",\"curl_loss\":"; array_json(o,r.curl_loss); o<<",\"eval\":[";
    f_json(o,r.eval[0]); o<<','; f_json(o,r.eval[1]); o<<']';
    if(laminar) { o<<",\"null\":["; f_json(o,r.null_eval[0]); o<<','; f_json(o,r.null_eval[1]); o<<']'; } o<<'}';
}
void manifest(std::ostream& o,int seed,const char* split,const std::vector<Discrete>& ds,const std::vector<Pair>& fs) {
    for(const auto& d:ds) o<<"N1 "<<seed<<' '<<split<<' '<<key(d)<<'\n';
    for(const auto& f:fs) o<<"N2 "<<seed<<' '<<split<<' '<<key(f.z)<<' '<<key(f.y)<<'\n';
}
int main(int argc,char** argv) {
    try {
        if(argc!=2) throw std::runtime_error("usage: dssc_stage2_neural OUTPUT_PREFIX");
        std::string prefix=argv[1]; bool train_only=prefix=="train_only";
        auto start=Clock::now(); const Ring ring;
        const GradientCheck gradient_check=check_curl_gradient();
        std::array<std::vector<Discrete>,Seeds> dt,de; std::array<std::vector<Pair>,Seeds> ft,fe;
        std::set<std::string> discrete_seen,z_seen,y_seen;
        // Independently seeded streams; deduplicate globally, with all training
        // splits generated before the held-out streams. No test data consumed
        // by optimization, epoch count, thresholds, or model selection.
        for(int split=0;split<2;++split) for(int seed=0;seed<Seeds;++seed) {
            Rng dr(310000+100*split+seed),fr(410000+100*split+seed);
            auto& ds=split?de[seed]:dt[seed]; auto& fs=split?fe[seed]:ft[seed];
            while(ds.size()<static_cast<size_t>(split?N1Test:N1Train)) {
                auto d=discrete_sample(dr); if(discrete_seen.insert(key(d)).second) ds.push_back(d);
            }
            while(fs.size()<static_cast<size_t>(split?N2Test:N2Train)) {
                auto f=ring.sample(fr); auto zk=key(f.z),yk=key(f.y);
                if(!z_seen.contains(zk) && !y_seen.contains(yk)) { z_seen.insert(zk); y_seen.insert(yk); fs.push_back(f); }
            }
        }
        std::ofstream mf(prefix+".splits"); mf.exceptions(std::ios::badbit|std::ios::failbit);
        for(int seed=0;seed<Seeds;++seed) { manifest(mf,seed,"train",dt[seed],ft[seed]); manifest(mf,seed,"test",de[seed],fe[seed]); } mf.close();
        double generation=elapsed(start);
        omp_set_dynamic(0); omp_set_num_threads(8);
        std::array<N1Result,Seeds> dr{}; std::array<FlowResult,2*Seeds> fr{};
        auto phase=Clock::now();
        #pragma omp parallel for schedule(static) num_threads(5)
        for(int seed=0;seed<Seeds;++seed) dr[seed]=n1(seed,dt[seed],de[seed],train_only);
        double seconds1=elapsed(phase); std::cerr<<"N1 complete: "<<seconds1<<" seconds\n";
        phase=Clock::now();
        #pragma omp parallel for schedule(dynamic,1) num_threads(8)
        for(int j=0;j<Seeds*2;++j) fr[j]=n2(j/2,j%2,ft[j/2],fe[j/2],ring,train_only);
        double seconds2=elapsed(phase); std::cerr<<"N2 complete: "<<seconds2<<" seconds\n";
        std::ofstream out(prefix+".json"); out.exceptions(std::ios::badbit|std::ios::failbit); out<<std::setprecision(17);
        out<<"{\"curl_gradient_check\":{\"jvp_relative\":"<<gradient_check.jvp_relative
           <<",\"parameter_gradient_relative\":"<<gradient_check.gradient_relative<<"},\"n1_train\":"<<N1Train<<",\"n1_test\":"<<N1Test<<",\"n2_train\":"<<N2Train<<",\"n2_test\":"<<N2Test
           <<",\"n1_epochs\":"<<E1<<",\"n2_epochs\":"<<E2<<",\"batch\":"<<Batch<<",\"n1_dense_heads_per_case\":"<<12*K
           <<",\"n1_trunk_macs\":"<<NI*NH<<",\"n1_head_macs\":"<<NH*PH+PH*V<<",\"n2_forward_macs\":"<<FI*FH+FH*FH+FH*D
           <<",\"train_only\":"<<(train_only?"true":"false")<<",\"seeds\":[";
        for(int seed=0;seed<Seeds;++seed) {
            if(seed) out<<',';
            out<<"{\"seed\":"<<seed<<",\"n1\":"; n1_json(out,dr[seed]);
            out<<",\"vanilla\":"; n2_json(out,fr[2*seed],false); out<<",\"laminar\":"; n2_json(out,fr[2*seed+1],true); out<<'}';
        }
        out<<"]}\n"; out.close();
        std::ofstream timing(prefix+".timing.json"); timing.exceptions(std::ios::badbit|std::ios::failbit); timing<<std::setprecision(17);
        timing<<"{\"generation\":"<<generation<<",\"n1_wall\":"<<seconds1<<",\"n2_wall\":"<<seconds2<<",\"total_wall\":"<<elapsed(start)<<",\"seeds\":[";
        for(int seed=0;seed<Seeds;++seed) {
            if(seed) timing<<',';
            timing<<"{\"seed\":"<<seed<<",\"n1_train\":"<<dr[seed].train_seconds<<",\"n1_eval\":"<<dr[seed].eval_seconds
                  <<",\"vanilla_train\":"<<fr[2*seed].train_seconds<<",\"vanilla_eval\":"<<fr[2*seed].eval_seconds
                  <<",\"laminar_train\":"<<fr[2*seed+1].train_seconds<<",\"laminar_eval\":"<<fr[2*seed+1].eval_seconds<<'}';
        }
        timing<<"]}\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
