#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <omp.h>
#include <immintrin.h>

using namespace std;
constexpr int NA=256, KA=24, NM=305, KB=16, AF=9, BF=18, BS=NM*BF+8;
constexpr int astride(int n) { return AF*n+n+n/4+n/8+4; }
constexpr array<string_view,9> armsA={"naive","remask","local","full","dense","rotated","blind","stale","infeasible"};
constexpr array<string_view,5> armsB1={"vanilla","lap","full","raw_m3","shift_linear"};
constexpr array<string_view,15> armsB2={"vanilla","lap","full","no_comb","no_honey","no_hodge","no_affine","no_gain","p1","linear","vanilla_m3","lap_m3","nu1","nu2","wrong_hodge"};
using AT=array<int32_t,KA*astride(NA)>;
using B1T=array<double,115>;
using B2T=array<double,KB*BS>;
struct AFixture {
    int n,s;
    array<int,NA> obs{},parent{},edge{};
    array<int,NA/8> anchors{},links{};
};
struct AInput { AFixture fix; array<int,NA> truth{}; };
AInput fixture_a(int n,int s) {
    AInput a{};
    auto &f=a.fix;
    f.n=n; f.s=s;
    for(int i=0;i<n;i++) {
        int b=i/8,j=i%8;
        a.truth[i]=((73*s+151*b+19*s*b+41)%256>>j)&1;
        f.obs[i]=a.truth[i]^(j==2||j==5);
        f.parent[i]=8*b+(i+7)%8;
    }
    for(int i=0;i<n;i++) f.edge[i]=a.truth[i]^a.truth[f.parent[i]];
    for(int b=0;b<n/8;b++) {
        f.anchors[b]=a.truth[8*b];
        f.links[b]=a.truth[8*b+7]^a.truth[(8*b+8)%n];
    }
    return a;
}
int tag(int n,int s,int arm,int k,int i) {
    return (((s*257+n)*16+arm)*25+k)*256+i;
}
struct alignas(64) ABank {
    array<int,NA> vals,timers,prior,tags;
};
struct alignas(64) AArena {
    ABank banks[2];
    array<int,NA> flips;
    array<int,NA+NA/4> rows;
    array<int,NA/8> ranks;
};
int prefix(const ABank& bank,const AFixture& f,int b,bool blind,int& reads) {
    int j=0;
    for(;j<8;j++) {
        int i=8*b+j;
        ++reads;
        if(bank.vals[i]<0 || (!blind && (j==0 ? bank.vals[i]!=f.anchors[b] :
                                       (bank.vals[i]^bank.vals[i-1])!=f.edge[i]))) break;
    }
    return j;
}
struct ARet {int ticks; bool stale,infeasible; int proposals,reads;};
ARet scan_a(const AFixture& input,int arm,AT& out,const AT* rotated=nullptr) {
    AFixture bad;
    const AFixture* fp=&input;
    if(arm==8) { bad=input; bad.edge[0]^=1; fp=&bad; }
    const AFixture& f=*fp;
    int n=f.n,s=f.s,stride=astride(n);
    bool ranked=arm>=3,blind=arm==6;
    AArena arena;
    auto* old=&arena.banks[0];
    auto* next=&arena.banks[1];
    fill_n(old->vals.begin(),n,-1);
    fill_n(old->timers.begin(),n,0);
    fill_n(old->prior.begin(),n,-1);
    fill_n(arena.flips.begin(),n,0);
    for(int i=0;i<n;i++) old->tags[i]=tag(n,s,arm,0,i);
    int count=0,reads=0;
    for(int k=0;k<KA;k++) {
        if(arm==7 && k==2) old->tags[0]-=256;
        for(int i=0;i<n;i++) {
            if(old->tags[i]!=tag(n,s,arm,k,i)) return {k,true,false,count,reads};
        }
        if(ranked) for(int b=0;b<n/8;b++) arena.ranks[b]=prefix(*old,f,b,blind,reads);
        int base=k*stride,tick_count=0;
        for(int i=0;i<n;i++) {
            int j=i%8,b=i/8,p=f.parent[i],value=old->vals[i],timer=0,prev=-1;
            bool closed=value>=0;
            bool compute=arm!=3 || !closed;
            if(arm==5) compute=(*rotated)[base+AF*p+8]!=0;
            int proposal=compute ? (j==0 ? f.anchors[b] : (old->vals[p]>=0 ? old->vals[p]^f.edge[i] : f.obs[i])) : -1;
            tick_count+=compute;
            double noise=((s+3*i+k)%3-1)*0.25;
            constexpr array<double,5> sigmas={0.25,0.5,1,2,4};
            double sigma=sigmas[k%5];
            double raw=sigma*(1-2*(old->vals[p]>=0)+noise);
            double z=raw/sigma;
            int reset=0;
            if(ranked && j==arena.ranks[b] && !closed) z=1+noise;
            if(arm==0) {
                if(k==0) value=proposal;
            } else if(closed) {
                if(ranked) {
                    if(j==arena.ranks[b]) reset=2;
                } else if(z<=(arm==1 ? 0.0 : -0.5)) reset=1;
                if(reset) value=-1;
            } else if(compute && z>=(arm==1 ? 0.0 : 0.5)) {
                timer=old->prior[i]==proposal ? old->timers[i]+1 : 1;
                prev=proposal;
                if(timer>=(arm==1 ? 1 : 2)) {value=proposal;timer=0;prev=-1;}
            }
            arena.flips[i]+=closed!=(value>=0);
            next->vals[i]=value; next->timers[i]=timer; next->prior[i]=prev;
            next->tags[i]=tag(n,s,arm,k+1,i);
            int pos=base+AF*i;
            const array<int,AF> record={value,timer,prev,proposal,reset,int(z*4),k+1,arena.flips[i],int(compute)};
            copy(record.begin(),record.end(),out.begin()+pos);
        }
        count+=tick_count;
        int v=0;
        for(int i=0;i<n;i++) {
            int p=f.parent[i];
            arena.rows[i]=next->vals[i]<0 || next->vals[p]<0 || (next->vals[i]^next->vals[p])!=f.edge[i];
            v+=arena.rows[i];
        }
        for(int b=0;b<n/8;b++) {
            int i=8*b;
            arena.rows[n+2*b]=next->vals[i]<0 || next->vals[i]!=f.anchors[b];
            arena.rows[n+2*b+1]=next->vals[i+7]<0 || next->vals[(i+8)%n]<0 ||
                (next->vals[i+7]^next->vals[(i+8)%n])!=f.links[b];
            v+=arena.rows[n+2*b]+arena.rows[n+2*b+1];
        }
        int rows=n+n/4;
        reads+=rows;
        int offset=base+AF*n;
        for(int i=0;i<rows;i++) out[offset+i]=blind ? 0 : arena.rows[i];
        offset+=rows;
        bool all_ranked=true;
        for(int b=0;b<n/8;b++) {
            int r=prefix(*next,f,b,blind,reads);
            all_ranked &= r==8;
            out[offset+b]=r;
        }
        bool release=(blind && all_ranked)||(!blind && v==0);
        bool infeasible=ranked && all_ranked && v!=0 && !blind;
        out[base+stride-4]=release;out[base+stride-3]=infeasible;
        out[base+stride-2]=tick_count;out[base+stride-1]=reads;
        swap(old,next);
        if(infeasible) return {k+1,false,true,count,reads};
    }
    return {KA,false,false,count,reads};
}

void key(ostream& o,string_view name) { o<<'"'<<name<<"\":"; }
void member(ostream& o,string_view name,auto value) { key(o,name);o<<value<<','; }
void array_json(ostream& o,const auto& a,int n) {
    o<<'[';
    for(int i=0;i<n;i++) {if(i) o<<',';o<<a[i];}
    o<<']';
}
void score_a(ostream& o,const AInput& input,int arm,const AT& trace,ARet ret) {
    auto f=input.fix;
    if(arm==8) f.edge[0]^=1;
    int n=f.n,stride=astride(n),best=n+n/4,completion=0,total=0,tail=0,maxflip=0,wrong=0,masks=0;
    bool false_release=false,released=false;
    array<int,KA> vs{},changes{};
    for(int k=0;k<ret.ticks;k++) {
        int base=k*stride,v=0,flips=0;
        auto label=[&](int i){return trace[base+AF*i];};
        masks=0;wrong=0;maxflip=0;
        for(int i=0;i<n;i++) {
            int a=label(i),b=label(f.parent[i]);
            v+=a<0 || b<0 || (a^b)!=f.edge[i];
            masks+=a<0;wrong+=a>=0 && a!=input.truth[i];
            int fi=trace[base+AF*i+7];
            flips+=fi;maxflip=max(maxflip,fi);
        }
        for(int b=0;b<n/8;b++) {
            int a=label(8*b),c=label(8*b+7),d=label((8*b+8)%n);
            v+=a<0||a!=f.anchors[b];
            v+=c<0||d<0||(c^d)!=f.links[b];
        }
        vs[k]=v;changes[k]=flips-total;total=flips;
        if(k>=16) tail+=changes[k];
        if(!masks) best=min(best,v);
        bool release=trace[base+stride-4]!=0;
        released|=release;false_release|=release&&v!=0;
        if(v==0) {if(!completion) completion=k+1;} else completion=0;
    }
    member(o,"ticks",ret.ticks);member(o,"stale",ret.stale);member(o,"infeasible",ret.infeasible);
    member(o,"proposals",ret.proposals);member(o,"row_reads",ret.reads);
    member(o,"final_v",vs[ret.ticks-1]);member(o,"best_latched_v",best);
    member(o,"masks",masks);member(o,"wrong",wrong);member(o,"completion",completion);
    member(o,"transitions",total);member(o,"max_flips",maxflip);member(o,"tail_flips",tail);
    member(o,"false_release",false_release);member(o,"released",released);
    key(o,"violations");array_json(o,vs,ret.ticks);o<<',';
    key(o,"changes");array_json(o,changes,ret.ticks);o<<',';
}
array<double,KB> clock_steps(bool warp) {
    array<double,KB> ds{};
    auto m=[](double u) {double u2=u*u,u3=u2*u;return 10*u3-15*(u3*u)+6*((u3*u)*u);};
    for(int k=0;k<KB;k++) ds[k]=warp ? m((k+1)/16.0)-m(k/16.0) : 1.0/16;
    return ds;
}
void scan_b1(int arm,B1T& out,double x0=0,double y0=1) {
    auto ds=clock_steps(arm==2||arm==3);
    double x=x0,y=y0;
    out[0]=x;out[1]=y;out[2]=x*x+y*y;
    bool shift=arm==2||arm==4;
    double gain=arm==1 ? 32.0/33 : 1;
    for(int k=0;k<KB;k++) {
        double d=ds[k];
        double fx=2*(shift ? -3*x+2.5*y : -x+5*y)*gain;
        double fy=2*(shift ? 2.5*x-3*y : -y)*gain;
        double tx=x+2*d*fx,ty=y+2*d*fy;
        x=x+0.5*(tx-x);y=y+0.5*(ty-y);
        array<double,7> record={fx,fy,tx,ty,x,y,x*x+y*y};
        copy(record.begin(),record.end(),out.begin()+3+7*k);
    }
}
void score_b1(ostream& o,const B1T& out) {
    double peak=1,prev=1;
    int increases=0;
    for(int k=0;k<KB;k++) {
        double e=out[9+7*k];
        peak=max(peak,e);increases+=e>prev+1e-12;prev=e;
    }
    member(o,"peak",sqrt(peak));member(o,"peak_squared",peak);
    member(o,"final",prev);member(o,"increases",increases);
}
struct Mode {int q,dx,dy,nx,ny,sign;};
using BFixture=array<Mode,NM>;
BFixture fixture_b2(int s,int task) {
    BFixture f{};
    int m=0;
    auto add=[&](int i,int j) {
        int q=i*i+j*j,sign=1-2*((37*(i+17)+67*(j+17)+29*s+11*s*(i+17))%101<50);
        f[m++]=task ? Mode{q,-j,i,i,j,sign} : Mode{q,i,j,-j,i,sign};
    };
    add(0,0);add(1,0);add(0,1);
    for(int i=-16;i<=16;i++) for(int j=-16;j<=16;j++)
        if((i>0||(i==0&&j>0))&&i*i+j*j>=64&&i*i+j*j<=256) add(i,j);
    if(m!=NM) throw runtime_error("incorrect mode count");
    return f;
}
struct alignas(64) BArena {array<double,NM*6> x;array<double,6> raw,f;};
void scan_b2(const BFixture& fix,int arm,B2T& out) {
    bool warp=arm!=0&&arm!=1&&arm!=9;
    auto ds=clock_steps(warp);
    bool base=arm==0||arm==1||arm==10||arm==11;
    bool comb=!base&&arm!=3,honey=!base&&arm!=4,hodge=!base&&arm!=5;
    int power=(arm==1||arm==11||arm==8)?1:2;
    double nu=arm==12 ? 1.0 : arm==13 ? 2.0 : 1.0/32;
    bool gain_on=arm!=0&&arm!=10&&arm!=7,project=arm!=6;
    BArena arena{};
    auto& x=arena.x;auto& raw=arena.raw;auto& f=arena.f;
    double elapsed=0;
    for(int k=0;k<KB;k++) {
        double d=ds[k],mid=elapsed+d/2,w=1+(mid-0.5)/2;
        elapsed+=d;
        double total=0,high=0,spread=0,keep=0,forbidden=0,err=0,dc=0,drift=0;
        for(int mode=0;mode<NM;mode++) {
            auto [q,dx,dy,nx,ny,sign]=fix[mode];
            for(int r=0;r<3;r++) {
                int l=1-r;
                double a,b;
                if(q==0) {a=0.125;b=-0.125;}
                else if(q==1) {
                    a=w*dx+sign*(l*dx/4.0+nx/2.0);
                    b=w*dy+sign*(l*dy/4.0+ny/2.0);
                } else {
                    a=double(sign*(dx+(1+l)*nx))/q;
                    b=double(sign*(dy+(1+l)*ny))/q;
                }
                raw[2*r]=a;raw[2*r+1]=b;
            }
            f=raw;
            if(comb) for(int c=0;c<2;c++) {
                double h=(raw[c]+raw[2+c])*0.5;
                f[c]=h;f[2+c]=raw[4+c];f[4+c]=h;
            }
            if(honey) for(int c=0;c<2;c++) {
                double mean=(f[c]+f[2+c]+f[4+c])/3;
                for(int r=0;r<3;r++) {int u=2*r+c;f[u]=0.25*f[u]+0.75*mean;}
            }
            if(q) {
                if(hodge) {
                    int hx=arm==14?nx:dx,hy=arm==14?ny:dy;
                    for(int r=0;r<3;r++) {
                        int u=2*r;
                        double dot=(hx*f[u]+hy*f[u+1])/q;
                        f[u]=hx*dot;f[u+1]=hy*dot;
                    }
                }
                if(gain_on) {
                    double g=1/(1+nu*(power==1?q:q*q));
                    for(double& u:f) u*=g;
                }
            }
            int start=mode*6;
            double* v=x.data()+start;
            // Six active binary64 lanes. The last two lanes are masked at load/store.
            constexpr __mmask8 lanes=0x3f;
            __m512d old=_mm512_maskz_loadu_pd(lanes,v);
            __m512d velocity=_mm512_maskz_loadu_pd(lanes,f.data());
            __m512d target=_mm512_add_pd(old,_mm512_mul_pd(_mm512_set1_pd(2*d),velocity));
            __m512d candidate=_mm512_add_pd(old,_mm512_mul_pd(_mm512_set1_pd(0.5),_mm512_sub_pd(target,old)));
            _mm512_mask_storeu_pd(v,lanes,candidate);
            if(q==0) for(int u=0;u<6;u++) {
                drift+=v[u]*v[u];
                if(project) v[u]=0;
            }
            int at=k*BS+mode*BF;
            copy(raw.begin(),raw.end(),out.begin()+at);
            copy(f.begin(),f.end(),out.begin()+at+6);
            copy_n(v,6,out.begin()+at+12);
            double weight=q==0?1.0:0.5,mx=(v[0]+v[2]+v[4])/3,my=(v[1]+v[3]+v[5])/3;
            for(int r=0;r<3;r++) {
                double a=v[2*r],b=v[2*r+1],e=weight*(a*a+b*b);
                total+=e;
                if(q>=64) high+=e;
                if(q==0) dc+=e;
                else {double dot=nx*a+ny*b;forbidden+=weight*dot*dot/q;}
                double ea=a-(q==1?dx:0),eb=b-(q==1?dy:0);
                err+=weight*(ea*ea+eb*eb);
                spread+=weight*((a-mx)*(a-mx)+(b-my)*(b-my));
            }
            if(q==1) keep+=0.5*(mx*mx+my*my);
        }
        array<double,8> metrics={total,high,spread,keep,forbidden,err,dc,drift};
        copy(metrics.begin(),metrics.end(),out.begin()+(k+1)*BS-8);
    }
}
void score_b2(ostream& o,const B2T& out) {
    auto p=out.end()-8;
    member(o,"total",p[0]);member(o,"high",p[1]);member(o,"spread",p[2]);member(o,"keep",p[3]);
    member(o,"forbidden",p[0]?p[4]/p[0]:0.0);member(o,"err",p[5]/3);member(o,"dc",p[6]);
    double dcmax=0,drift=0;
    for(int k=0;k<KB;k++) {dcmax=max(dcmax,out[(k+1)*BS-2]);drift=max(drift,out[(k+1)*BS-1]);}
    member(o,"dc_max",dcmax);member(o,"drift",drift);member(o,"proposals",KB*NM*3);
}
array<int,4> p1(int k,bool ranked) {
    array<int,3> l{},timer{};
    int changes=0;
    for(int tick=0;tick<k;tick++) {
        auto next=l;
        for(int i=0;i<3;i++) {
            int p=(i+2)%3,z=1-2*l[p];
            if(l[i]) {if(z<0&&(!ranked||p<i)) next[i]=0;timer[i]=0;}
            else {
                timer[i]=z>0?timer[i]+1:0;
                if(timer[i]==2) {next[i]=1;timer[i]=0;}
            }
        }
        for(int i=0;i<3;i++) changes+=l[i]!=next[i];
        l=next;
    }
    return {changes,l[0],l[1],l[2]};
}
template<typename T,size_t N>
void save(ostream& json,ofstream& data,const array<T,N>& trace,size_t len) {
    member(json,"offset",data.tellp());
    key(json,"length");json<<len<<'}';
    data.write(reinterpret_cast<const char*>(trace.data()),len*sizeof(T));
    if(!data) throw runtime_error("trace write failed");
}
// Exact rational witness panel, bounded by the fixture's 128-bit cap.
struct Q {
    int64_t n,d;
    Q(int64_t a=0,int64_t b=1):n(a),d(b) {
        if(!d) throw runtime_error("zero denominator");
        if(d<0) {n=-n;d=-d;}
        auto g=gcd(n,d);n/=g;d/=g;
    }
    friend Q operator+(Q a,Q b) {return {a.n*b.d+b.n*a.d,a.d*b.d};}
    friend Q operator-(Q a,Q b) {return {a.n*b.d-b.n*a.d,a.d*b.d};}
    friend Q operator*(Q a,Q b) {return {a.n*b.n,a.d*b.d};}
    friend Q operator/(Q a,Q b) {return {a.n*b.d,a.d*b.n};}
    friend bool operator==(Q a,Q b) {return a.n==b.n&&a.d==b.d;}
    bool positive() const {return n>0;}
    int floor() const {return int(n/d-(n<0&&n%d!=0));}
};
using VQ=array<Q,2>;
using MQ=array<VQ,2>;
VQ mv(MQ a,VQ x) {return {a[0][0]*x[0]+a[0][1]*x[1],a[1][0]*x[0]+a[1][1]*x[1]};}
Q dot(VQ a,VQ b) {return a[0]*b[0]+a[1]*b[1];}
MQ transpose(MQ a) {return {{{a[0][0],a[1][0]},{a[0][1],a[1][1]}}};}
MQ product(MQ a,MQ b) {
    MQ c{};
    auto t=transpose(b);
    for(int i=0;i<2;i++) for(int j=0;j<2;j++) c[i][j]=dot(a[i],t[j]);
    return c;
}
MQ subtract(MQ a,MQ b) {
    for(int i=0;i<2;i++) for(int j=0;j<2;j++) a[i][j]=a[i][j]-b[i][j];
    return a;
}
MQ scale(Q s,MQ a) {
    for(auto& row:a) for(auto& x:row) x=s*x;
    return a;
}
Q det(MQ a) {return a[0][0]*a[1][1]-a[0][1]*a[1][0];}
Q energy(VQ a) {return dot(a,a);}
MQ step(MQ j,Q h) {
    auto a=scale(h,j);a[0][0]=a[0][0]+1;a[1][1]=a[1][1]+1;return a;
}
void witnesses(ostream& o) {
    bool first=true;
    auto emit=[&](string_view name,initializer_list<Q> values) {
        if(!first) o<<',';
        first=false;key(o,name);o<<'[';
        bool f=true;
        for(Q x:values) {if(!f) o<<',';f=false;o<<'"'<<x.n<<'/'<<x.d<<'"';}
        o<<']';
    };
    MQ I={{{1,0},{0,1}}},J={{{-1,5},{0,-1}}},S={{{-1,Q(5,2)},{Q(5,2),-1}}};
    MQ Jr={{{-3,Q(5,2)},{Q(5,2),-3}}};
    VQ e2={0,1},e1={1,0},ones={1,1},odd={1,-1};
    auto sr=step(Jr,Q(1,4));
    emit("symmetrization",{energy(mv(step(J,Q(1,2)),e2)),energy(mv(step(S,Q(1,2)),e2)),
                           energy(mv(step(S,Q(1,2)),ones))/energy(ones),
                           mv(sr,ones)[0],mv(sr,odd)[0],mv(step(Jr,Q(1,2)),odd)[0]});
    MQ a={{{Q(1,2),2},{0,Q(1,2)}}};
    auto ab=product(a,transpose(a));auto ex=mv(ab,ones);
    emit("stable_factors",{a[0][0],a[1][1],ex[0],ex[1],det(ab)});
    auto gain=[](Q nu,int q,int p){return Q(1)/(1+nu*(p==1?q:q*q));};
    emit("spectral",{gain(Q(1,2),1,1)/gain(Q(1,2),16,1),gain(Q(1,2),1,2)/gain(Q(1,2),16,2),
                     gain(Q(1,2),1,2)*gain(Q(1,2),1,2),gain(Q(1,32),1,2)/gain(Q(1,32),64,2)});
    // Solve the two active affine constraints, then evaluate stationarity and slack.
    MQ constraints={{{1,0},{-1,1}}};
    VQ b={Q(1,2),0},rhs={0,1};
    Q determinant=det(constraints);
    VQ y={(rhs[0]*constraints[1][1]-rhs[1]*constraints[0][1])/determinant,
           (constraints[0][0]*rhs[1]-constraints[1][0]*rhs[0])/determinant};
    VQ mu={y[0]-b[0]+y[1]-b[1],y[1]-b[1]};
    VQ stat=mv(transpose(constraints),mu);
    Q gap=rhs[1]-dot(constraints[1],b);
    VQ seq={b[0]+constraints[1][0]*gap/2,b[1]+constraints[1][1]*gap/2};
    emit("kkt",{y[0],y[1],mu[0],mu[1],stat[0]-(y[0]-b[0]),stat[1]-(y[1]-b[1]),
                dot(constraints[0],y)-rhs[0],dot(constraints[1],y)-rhs[1],seq[0],seq[1]});
    MQ empty={{{1,0},{-1,0}}};
    auto farkas=mv(transpose(empty),ones);
    emit("farkas",{farkas[0],farkas[1],dot(ones,rhs)});
    Q x=0;
    int x1=(1-x/2).floor(),x2=(1-Q(x1)/2).floor();
    Q stuck=(1+Q(1)/2).floor();
    emit("floor",{x1,x2,stuck,1+stuck/2-stuck,1-Q(2,3)/2-Q(2,3)});
    MQ c={{{Q(3,4),Q(1,4)},{Q(1,4),Q(3,4)}}};
    emit("alias",{mv(c,odd)[0],mv(c,odd)[0]+odd[0]});
    MQ zero{};
    auto shared=subtract(I,I),independent=subtract(I,zero);
    emit("verifier",{det(shared),energy(mv(shared,e1)),det(independent),energy(mv(independent,e1))});
    MQ pencil={{{-1,Q(1,2)},{Q(1,2),-1}}};
    Q cut=Q(0)-dot(odd,mv(pencil,odd))/energy(odd);
    MQ atcut=subtract(scale(cut,I),scale(-1,pencil)),atone=subtract(I,scale(-1,pencil));
    emit("lakatos",{cut,atcut[0][0],det(atcut),atone[0][0],atone[1][1],dot(odd,mv(atone,odd))});
    MQ B={{{Q(3,4),Q(1,8)},{0,Q(3,4)}}},P={{{Q(16,7),Q(24,49)},{Q(24,49),Q(884,343)}}},
       M={{{1,0},{0,4}}};
    auto gram=[&](MQ metric){return product(product(transpose(B),metric),B);};
    auto residual=subtract(subtract(P,gram(P)),I);
    auto pn=subtract(scale(Q(16,25),P),gram(P)),mn=subtract(scale(Q(16,25),M),gram(M)),
         en=subtract(scale(Q(16,25),I),gram(I)),pe=subtract(scale(Q(4,5),P),gram(P));
    emit("lyapunov",{residual[0][0],residual[0][1],residual[1][0],residual[1][1],
                     pe[0][0],det(pe),det(pn),mn[0][0],det(mn),det(en)});
    MQ D={{{1,0},{0,Q(1,2)}}},G={{{Q(1,2),Q(1,2)},{Q(1,2),Q(1,2)}}};
    auto comm=subtract(product(J,D),product(D,J));
    auto gd=mv(product(G,D),e1),dg=mv(product(D,G),e1);
    emit("anisotropy",{comm[0][1],gd[0],gd[1],dg[0],dg[1]});
    auto ge=mv(G,e1);
    emit("metric",{dot(ge,mv(M,ge)),energy({1,1}),Q(9,10)*(1+Q(3,20))});
    emit("oblique_comb",{energy(mv({{{1,0},{1,0}}},e1)),Q(9,8)*Q(9,8),Q(2)*Q(2)});
    emit("honey_before_constraint",{Q(1,4)*e2[1]});
    MQ diagblind={{{0,Q(1,2)},{Q(1,2),0}}};
    emit("diagonal_blind",{diagblind[0][0],diagblind[1][1],dot(odd,mv(diagblind,odd))});
}

using Steady=chrono::steady_clock;
double ms(Steady::time_point t) {return chrono::duration<double,milli>(Steady::now()-t).count();}
void science() {
    array<double,9> a_times{};
    array<double,5> b1_times{};
    array<double,15> b2_times{};
    double shadow_time=0;
    ofstream o("cpp20_results.json");
    o<<setprecision(17)<<boolalpha<<"{\"A\":{";
    {
        ofstream data("cpp20_A.bin",ios::binary);
        AT trace{},full{};
        bool first=true;
        for(int n:{64,128,256}) for(int s=0;s<32;s++) {
            auto input=fixture_a(n,s);
            for(int arm=0;arm<int(armsA.size());arm++) {
                if(!first) o<<',';
                first=false;
                key(o,to_string(n)+"/"+to_string(s)+"/"+string(armsA[arm]));o<<'{';
                auto start=Steady::now();
                ARet ret=scan_a(input.fix,arm,trace,&full);
                a_times[arm]+=ms(start);
                if(arm==3) full=trace;
                score_a(o,input,arm,trace,ret);
                save(o,data,trace,ret.ticks*astride(n));
            }
        }
    }
    o<<"},\"B1\":{";
    {
        ofstream data("cpp20_B1.bin",ios::binary);
        B1T trace{};
        for(int arm=0;arm<int(armsB1.size());arm++) {
            if(arm) o<<',';
            key(o,armsB1[arm]);o<<'{';
            auto start=Steady::now();scan_b1(arm,trace);b1_times[arm]+=ms(start);score_b1(o,trace);save(o,data,trace,trace.size());
        }
    }
    o<<"},\"B2\":{";
    {
        ofstream data("cpp20_B2.bin",ios::binary);
        auto trace=make_unique<B2T>();
        bool first=true;
        for(int s=0;s<32;s++) for(int task=0;task<2;task++) {
            auto f=fixture_b2(s,task);
            for(int arm=0;arm<int(armsB2.size());arm++) {
                if(!first) o<<',';
                first=false;
                key(o,to_string(s)+"/"+to_string(task)+"/"+string(armsB2[arm]));o<<'{';
                auto start=Steady::now();scan_b2(f,arm,*trace);b2_times[arm]+=ms(start);score_b2(o,*trace);save(o,data,*trace,trace->size());
            }
        }
    }
    o<<"},\"shadow\":{";
    auto trace=make_unique<B2T>();
    bool first=true;
    for(int s=0;s<32;s++) for(int task=0;task<2;task++) {
        auto f=fixture_b2(s,task);
        array<double,3> sums{};
        for(int arm=0;arm<3;arm++) {
            auto start=Steady::now();scan_b2(f,arm,*trace);shadow_time+=ms(start);
            for(double value:*trace) sums[arm]+=value;
        }
        if(!first) o<<',';
        first=false;key(o,to_string(s)+"/"+to_string(task));array_json(o,sums,3);
    }
    o<<"},\"controls\":{";
    key(o,"p1_12");array_json(o,p1(12,false),4);o<<',';
    key(o,"p1_24");array_json(o,p1(24,false),4);o<<',';
    key(o,"p1_ranked");array_json(o,p1(24,true),4);o<<',';key(o,"witnesses");o<<'{';witnesses(o);o<<'}';
    o<<"}}\n";
    ofstream times("cpp20_ablation_times.json");
    times<<setprecision(17)<<"{\"A\":";
    array_json(times,a_times,9);times<<",\"B1\":";array_json(times,b1_times,5);
    times<<",\"B2\":";array_json(times,b2_times,15);
    times<<",\"shadow\":"<<shadow_time<<"}\n";
}
void bench() {
    vector<AFixture> ca;
    for(int n:{64,128,256}) for(int s=0;s<32;s++) ca.push_back(fixture_a(n,s).fix);
    vector<BFixture> cb;
    for(int s=0;s<32;s++) for(int t=0;t<2;t++) cb.push_back(fixture_b2(s,t));
    vector<AT> ta(ca.size());
    vector<B1T> tb1(4096);
    vector<array<double,2>> initial(tb1.size(),{0,1});
    vector<B2T> tb2(cb.size());
    int threads=0;
    #pragma omp parallel
    {
        #pragma omp single
        threads=omp_get_num_threads();
    }
    cout<<"ready "<<threads<<'\n'<<flush;
    string suite;int repeat;
    while(cin>>suite>>repeat) {
        auto start=Steady::now();
        for(int r=0;r<repeat;r++) {
            if(suite=="A") {
                #pragma omp parallel for schedule(static)
                for(int i=0;i<int(ca.size());i++) scan_a(ca[i],3,ta[i]);
            } else if(suite=="B1") {
                #pragma omp parallel for schedule(static)
                for(int i=0;i<int(tb1.size());i++) scan_b1(2,tb1[i],initial[i][0],initial[i][1]);
            } else {
                #pragma omp parallel for schedule(static)
                for(int i=0;i<int(cb.size());i++) scan_b2(cb[i],2,tb2[i]);
            }
        }
        double elapsed=ms(start),checksum=0;
        if(suite=="A") for(size_t i=0;i<ta.size();i++) for(int j=0;j<KA*astride(ca[i].n);j++) checksum+=ta[i][j];
        else if(suite=="B1") for(auto& a:tb1) for(double v:a) checksum+=v;
        else for(auto& a:tb2) for(double v:a) checksum+=v;
        cout<<setprecision(17)<<elapsed<<' '<<checksum<<'\n'<<flush;
    }
}
void roof() {
    constexpr size_t n=1u<<24;
    constexpr int rounds=1<<22;
    vector<double> source(n,1.25),dest(n,0),sums(omp_get_max_threads()*8);
    string kind;int repeats;double mul,add;
    cout<<"ready "<<omp_get_max_threads()<<'\n'<<flush;
    while(cin>>kind>>repeats>>mul>>add) {
        auto start=Steady::now();
        for(int rep=0;rep<repeats;rep++) {
            #pragma omp parallel
            {
                int tid=omp_get_thread_num(),nt=omp_get_num_threads();
                if(kind=="W") {
                    size_t begin=n*tid/nt,end=n*(tid+1)/nt;
                    copy(source.begin()+begin,source.begin()+end,dest.begin()+begin);
                } else {
                    __m512d acc=_mm512_setr_pd(1,2,3,4,5,6,7,8);
                    __m512d a=_mm512_set1_pd(mul),b=_mm512_set1_pd(add);
                    for(int k=0;k<rounds;k++) acc=_mm512_add_pd(_mm512_mul_pd(acc,a),b);
                    _mm512_storeu_pd(sums.data()+tid*8,acc);
                }
            }
        }
        double elapsed=ms(start),checksum=0;
        if(kind=="W") for(double v:dest) checksum+=v;
        else for(double v:sums) checksum+=v;
        cout<<setprecision(17)<<elapsed<<' '<<checksum<<'\n'<<flush;
    }
}
void footprint() {
    cout<<"{\"A_arena\":"<<sizeof(AArena)<<",\"A_fixture\":"<<sizeof(AFixture)
        <<",\"A_trace_max\":"<<sizeof(AT)<<",\"B1_trace\":"<<sizeof(B1T)
        <<",\"B2_arena\":"<<sizeof(BArena)<<",\"B2_fixture\":"<<sizeof(BFixture)
        <<",\"B2_trace\":"<<sizeof(B2T)<<",\"cache_line\":64,\"L1\":49152,\"L2\":1310720}\n";
}
int main(int argc,char** argv) {
    string_view mode=argc>1?argv[1]:"";
    if(mode=="--bench") bench();
    else if(mode=="--footprint") footprint();
    else if(mode=="--roof") roof();
    else science();
}
