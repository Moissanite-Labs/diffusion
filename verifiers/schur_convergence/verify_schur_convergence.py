"""Exact-rational Gaussian Schur convergence audit. Standard library only.

The D3 and D4 constants match the repository operator verifiers. The bundled
136-row schedule table is pinned by SHA-256 before it is parsed.
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import prod
from pathlib import Path
import json
import os
import stat

ROOT = Path(__file__).resolve().parent
DIGEST = "bdd4c964c31f2890303d31dfb665468871e27a57690466a3745c5028e6ecc9ee"
P = ((Q(2), Q(1, 5)), (Q(1, 5), Q(1)))
A, U = Q(3, 5), Q(4, 5)
B, V = Q(5, 13), Q(12, 13)
D3 = ((Q(1), Q(0)), (Q(4, 5), Q(3, 5)), (A, U), (B, V))
MODES = (Q(1, 2), Q(1), Q(2), Q(5))
IJ = range(2)


class Mismatch(ValueError):
    pass


def equal(actual, expected, label):
    if actual != expected:
        raise Mismatch(label)


def fixture(path):
    """Only read the pinned local file. Reject special files before parsing."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            meta = os.fstat(fd)
            equal(stat.S_ISREG(meta.st_mode), True, "regular schedule file")
            equal(meta.st_size, 62139, "schedule size")
            data = os.read(fd, 62140)
        finally:
            os.close(fd)
    except OSError as exc:
        raise Mismatch("schedule I/O") from exc
    equal(sha256(data).hexdigest(), DIGEST, "table digest")
    return data


def update(c, k, scale, noise, sign):
    """Observe scale times coordinate k, with independent variance noise."""
    pivot = noise + scale**2*c[k][k]
    after = tuple(tuple(c[i][j] + sign*scale**2*c[i][k]*c[k][j]/pivot
                        for j in IJ) for i in IJ)
    return pivot, after


def scan(order, *, sign=-1, stale=False, noise=None, conditional=U**2,
         scale=B/A, cross=P[0][1]):
    # X=x1, Y=x0. Update Cov(X) and Cov(X|Y) independently.
    beta = 1-(B/A)**2 if noise is None else noise
    c = ((A*A*2+U*U, A*A*cross), (A*A*cross, A*A+U*U))
    d = ((conditional, Q(0)), (Q(0), conditional))
    initial = c
    factors = []
    for k in order:
        p, c = update(initial if stale else c, k, scale, beta, sign)
        q, d = update(d, k, scale, beta, sign)
        factors.append(p/q)
    return tuple(factors), c, d


def oracle(order):
    """Direct likelihood for x2|x0, never using x1, its transition or pivots."""
    # Invert the posterior precision explicitly by a 2x2 adjugate.
    rho = Q(25, 144)
    ratios = [Q(1)]
    for n in (1, 2):
        seen = order[:n]
        m = Q(25, 49) + rho*(0 in seen)
        h = Q(-5, 49)
        l = Q(50, 49) + rho*(1 in seen)
        post_det = 1/(m*l-h*h)
        ratios.append(Q(49, 25)/post_det)
    # Batch determinant of I + rho P.
    batch = 1 + 3*rho + Q(49, 25)*rho**2
    equal(ratios[-1], batch, "batch")
    return (ratios[1], ratios[2]/ratios[1]), batch


def reverse_schedule(schedule):
    return tuple(tuple(s for s in MODES if s*a*a >= b*b)
                 for a,b in reversed(schedule))


def table(raw):
    """Posterior via elimination of the observed scalar in a covariance block."""
    prev = {}
    result = []
    for line in raw.splitlines():
        row = json.loads(line)
        name = row["name"]
        c, s, a, beta = (Q(row[k]) for k in ("c","s","a","beta"))
        t, old = prev.get(name, (0,Q(0)))
        cov = a*old
        marginal = a*cov+beta
        post = old - cov*cov/marginal
        # det [[old,cov],[cov,marginal]] = old * beta, including old=0.
        result.append(((t+1, marginal, post, marginal*post, 1+c*c/marginal),
                       (row["t"], s*s, Q(row["pvar"]), old*beta, Q(row["wv"]))))
        prev[name] = (t+1, s*s)
    return result, {key:t for key,(t,_) in prev.items()}


def pencil(w):
    # F3 at t=1. The two free diagonal entries both increase by delta.
    x,y = w
    return -(x*y)/(x*x+y*y)


def verify():
    orders = ((0,1),(1,0))
    target, batch = oracle(orders[0])
    outputs = []
    paths = []
    for order in orders:
        g, c, d = scan(order)
        paths.append(g)
        expected, _ = oracle(order)
        equal(g, expected, "prefix")
        equal(prod(g), batch, "endpoint")
        outputs.append((c,d))
    equal(outputs[0], outputs[1], "order")
    chosen, null = paths
    equal(target[0] > null[0], True, "selection")
    print("D4 selected", *target, "swapped", *null, "both products", batch)
    print("D4 stale product", prod(scan(orders[0],stale=True)[0]))
    # A second equal-cost sham rotates both rows by the same orthogonal map.
    # det of the rotated batch computed from rotated prior entries.
    x,y = Q(3,5), Q(4,5)
    r = B**2/V**2
    z = P[0][1]
    p = 2*x*x+2*z*x*y+y*y
    q = 2*y*y-2*z*x*y+x*x
    h = z*(x*x-y*y)-x*y
    equal((1+r*p)*(1+r*q)-(r*h)**2, batch, "rotation")
    sets = reverse_schedule(D3)
    counts = tuple(map(len,sets))
    equal(counts, (0,2,3,4), "D3 counts")
    shuffled = (D3[0],D3[2],D3[1],D3[3])
    disordered = tuple(map(len,reverse_schedule(shuffled)))
    equal(disordered, (0,3,2,4), "D3 shuffled")
    # Gain >= 2 iff at least half survives. The noiseless endpoint is separate.
    for (a,b), active in zip(reversed(D3[1:]),sets[:-1],strict=True):
        for s in MODES:
            equal(1+s*a*a/(b*b) >= 2, s in active, "gain threshold")
    ranks = []
    for (a,b),(c,d) in zip(D3,D3[1:]):
        ranks.append(sum(s*b*b/(s*a*a+b*b) != s*d*d/(s*c*c+d*d) for s in MODES))
    equal(ranks,[4,4,4],"full rank")
    print("D3 reverse",counts,"shuffled",disordered,"posterior delta ranks",ranks)
    raw = fixture(ROOT/"evidence/schedules.jsonl")
    # A regular script cannot have children. Require a typed I/O rejection.
    try:
        fixture(Path(__file__)/"impossible.jsonl")
    except Mismatch as error:
        equal(str(error), "schedule I/O", "I/O classification")
    else:
        raise RuntimeError("invalid file accepted")
    records, lengths = table(raw)
    equal(lengths,dict(short=8,uniform=64,late=32,early=32),"coverage")
    for actual, expected in records:
        equal(actual, expected, "scalar Schur")
    print("DDPM rows",len(records),"positive",sum(a[2]>0 for a,_ in records),"point masses",len(lengths))
    cut = pencil((Q(1),Q(-1)))
    equal(cut,Q(1,2),"PSD dual")
    equal(pencil((Q(1),Q(0))),0,"coordinate null")
    equal((cut*cut-Q(1,4),cut>0),(0,True),"PSD primal")
    print("F3 common diagonal repair",cut,"coordinate null 0")
    defects = {
        "plus": scan(orders[0],sign=1)[0],
        "stale": scan(orders[0],stale=True)[0],
        "marginal_noise": scan(orders[0],noise=V*V)[0],
        "unscaled": scan(orders[0],scale=Q(1))[0],
        "known_target_as_exact_X": scan(orders[0],conditional=Q(0))[0],
        "decorrelate": scan(orders[0],cross=Q(0))[0],
        "duplicate": scan((0,0))[0],
        "skip": scan((0,))[0],
    }
    trials = [(name, chosen, bad, target) for name,bad in defects.items()]
    trials.extend([("D3_swap",counts,disordered,(0,2,3,4)),
                   ("wrong_ray",cut,pencil((Q(1),Q(1))),Q(1,2))])
    # Mutate an actual numeric field, bypassing the file digest to test the math.
    row = json.loads(raw.splitlines()[1])
    row["pvar"] = str(Q(row["pvar"])+Q(1,1000))
    changed = raw.splitlines()
    changed[1] = json.dumps(row).encode()
    trials.append(("posterior",records[1][1],table(b"\n".join(changed))[0][1][1],records[1][0]))
    caught = []
    for label,clean,bad,good in trials:
        equal(clean,good,label)
        try:
            equal(bad,good,label)
        except Mismatch as err:
            equal(str(err),label,"wrong rejection")
            caught.append(label)
        else:
            raise RuntimeError("escaped: "+label)
    print("faults",len(caught),"/",len(trials),*caught)
    print("PASS")


if __name__ == "__main__":
    verify()
