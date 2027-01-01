"""Cross-execute the Schur downdate against repository operators and the cache log."""
from fractions import Fraction as Q
from pathlib import Path
from contextlib import redirect_stdout
import io
import runpy
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO / "verifiers"))


class Gate:
    def __init__(self, passed, metric, bound, detail):
        self.passed = passed
        self.metric = metric
        self.bound = bound
        self.detail = detail

    def to_dict(self):
        return {"passed": self.passed, "metric": self.metric,
                "bound": self.bound, "detail": self.detail}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def frame_parity_gate(frames, records):
    return Gate(frames == records, str(records), "== " + str(frames), "")


def equivariance_gate(budget, scores, allowed_drop, required):
    missing = [label for label in required if scores.get(label, 0) < 1 - allowed_drop]
    metric = str(1 - min(scores.values()))
    detail = "violated by: " + ", ".join(missing) if missing else str(len(required)) + " perturbations held"
    return Gate(not missing, metric, "<= 0", detail)


def positive_control_gate(score, bound):
    return Gate(score >= bound, str(score), ">= " + str(bound), "")


def det_exact(m):
    return m[0][0]*m[1][1] - m[0][1]*m[1][0]


def quad(m, v):
    return sum(v[i]*m[i][j]*v[j] for i in range(2) for j in range(2))


def woodbury_downdate(p, v, noise):
    pv = [sum(p[i][j]*v[j] for j in range(2)) for i in range(2)]
    denom = noise + quad(p, v)
    return [[p[i][j] - pv[i]*pv[j]/denom for j in range(2)] for i in range(2)]


def ap2(r, u):
    return (r[0][0]*u[0] + r[0][1]*u[1], r[1][0]*u[0] + r[1][1]*u[1])


def dot2(u, v):
    return u[0]*v[0] + u[1]*v[1]


def cross2(u, v):
    return u[0]*v[1] - u[1]*v[0]


def delta4(f, x, h, y, k):
    def add(a, b):
        return tuple(u + v for u, v in zip(a, b))
    return f(add(add(x, h), k)) - f(add(x, h)) - f(add(x, k)) + f(x)


D = runpy.run_path(str(REPO / "verifiers/verify_diffusion_operators.py"))
with redirect_stdout(io.StringIO()):
    F = runpy.run_path(str(REPO / "verifiers/verify_flow_plc_diffusion_operators.py"))
print('upstream checks', [(key, D[key]()["exact_checks"]) for key in ('d1','d2','d3','d4','d7')])

# Cross-execute the Gaussian downdate with the repository 2x2 matrix algebra.
prior = D['mat']([[2,Q(1,5)],[Q(1,5),1]])
def marginal(a, s):
    return D['madd'](D['mscale'](prior,a*a), D['mscale'](D['eye'](2),s*s))
a, b = Q(3,5), Q(5,13)
c = marginal(a,Q(4,5))
d = D['mscale'](D['eye'](2),Q(16,25))
z = marginal(b,Q(12,13))
post = D['msub'](prior,D['mscale'](D['mmul'](D['mmul'](prior,D['minv'](z)),prior),b*b))
ratio = det_exact([list(row) for row in prior])/det_exact([list(row) for row in post])
for order in ((0,1),(1,0)):
    m, n = [list(row) for row in c], [list(row) for row in d]
    gain = Q(1)
    for k in order:
        v = [b/a*(k==j) for j in range(2)]
        noise = 1-(b/a)**2
        gain *= (quad(m,v)+noise)/(quad(n,v)+noise)
        m, n = (woodbury_downdate(p,v,noise) for p in (m,n))
    check(gain==ratio==Q(32761,20736),'D4 det')
    print('live D4',order,gain)

# Direct invariance check and mixed-difference obstruction on a probability table.
u, v = (Q(1),Q(0)), (Q(0),Q(1))
R = ((Q(3,5),Q(-4,5)),(Q(4,5),Q(3,5)))
ru, rv = ap2(R,u), ap2(R,v)
for key, fn in (('dot',dot2),('cross',cross2)):
    check(fn(u,v)==fn(ru,rv),'tied '+key)
check(dot2(u,ru)==Q(3,5),'untied')
print('tied (dot,cross)',dot2(ru,rv),cross2(ru,rv),'one-sided dot',dot2(u,ru))
zero = (0,0,0,0)
def contrast(table):
    return delta4(lambda t: table[2*t[0]+t[1]], zero, (1,0,0,0), zero, (0,1,0,0))
joint = [Q(1,2),0,0,Q(1,2)]
independent = [Q(1,4)]*4
check((contrast(joint),contrast(independent))==(1,0),'mixed')
print('D7 mixed difference',contrast(joint),contrast(independent))

# Unit-variance mode, unit-noise additional read at either of two steps.
for a,b in [(Q(5,13),Q(12,13)),(Q(4,5),Q(3,5))]:
    print('D3 total gain',1+a*a/(b*b),'extra read gain',1+b*b)
lo, hi = Q(92,100), Q(98,100)
print('relay switches interior, endpoints',*(F['simulate_latch'](signals,hi,lo)
      for signals in ([hi-Q(1,100),lo+Q(1,100)]*4,[hi,lo]*4)))

# Apply exact top-1 parity gates to the audited cache rows with both arms required.
lines = (ROOT/'evidence/cache_audit.txt').read_text().splitlines()
weight_pin = lines[0].split()[1]
check(len(weight_pin)==64 and all(c in '0123456789abcdef' for c in weight_pin),'weight pin')
n = int(lines[1].split(' open ')[1].split()[1])
records = [line.split() for line in lines[9:]]
check(frame_parity_gate(4,len(records)).passed,'cases')
for layer in ('0','12'):
    scores = {label:Q(n-int(diff),n) for l,label,count,change,diff in records if l==layer and count=='35'}
    gate = equivariance_gate(1,scores,0,required=('first','shuffled'))
    check(gate.passed == (layer=='0'),'gate')
    print('cache exact top1 parity',layer,gate.to_dict())
    if layer=='0':
        check(positive_control_gate(min(scores.values()),1).passed,'control')
        check(not equivariance_gate(1,{'first':1},0,required=('first','shuffled')).passed,'dropped arm')
