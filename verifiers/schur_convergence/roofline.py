"""Conditional FP16 traffic/compute envelope, never a latency estimate."""
from fractions import Fraction as Q

shapes = {
    'trunk_896': [(896,896),(896,128),(896,4864),(4864,896),(896,151936)],
    'net_n1': [(160,128),(128,32),(32,8)],
    'net_n2': [(32,224),(224,224),(224,16)],
    'dit_768': [(768,2304),(768,768),(768,3072),(3072,768),(768,50258),(128,4608),(128,1536)],
    'trunk_1024': [(1024,2048),(2048,1024),(1024,1024),(1024,3072),(3072,1024),(1024,151936)],
}

def intervals(h, ridge, fraction, storage, eta, speed):
    # Work in units of time to stream one dense weight matrix.
    # Intersect each linear dense region with BOTH halfspaces for sparse.
    pivot = 1/(1/ridge-h) if h*ridge < 1 else None
    regions = [(0,pivot,1,h)]
    if pivot is not None:
        regions.append((pivot,None,0,1/ridge))
    spans = []
    for lo,hi,b,m in regions:
        for bs,ms in ((storage,h),(0,fraction/(eta*ridge))):
            delta = speed*ms-m
            rhs = b-speed*bs
            if delta > 0:
                hi = rhs/delta if hi is None else min(hi,rhs/delta)
            elif delta < 0:
                lo = max(lo,rhs/delta)
            elif rhs < 0:
                hi = -1
        if hi is None or hi>=lo:
            if spans and spans[-1][1]==lo:
                spans[-1] = (spans[-1][0],hi)
            else:
                spans.append((lo,hi))
    return ','.join(f"{a}..{b if b is not None else 'inf'}" for a,b in spans) or 'empty'

print("shape d n topK rank TF/s ridge_exact ridge_decimal eta1_1x eta1_3x etaQuarter_1x etaQuarter_3x")
for name, pairs in shapes.items():
    for d,n in pairs:
        h = Q(1,d)+Q(1,n)
        for k,r in ((14,8),(10,4)):
            f = Q(k,64)+r*h
            g = Q(k,512)+r*h
            for peak in (37,38,40):
                R = Q(peak*1000,332)
                edge = R/(1-R*h) if R*h<1 else None
                print(name,d,n,k,r,peak,edge,round(float(edge),2) if edge else 'never',
                      *(intervals(h,R,f,g,e,S) for e in (1,Q(1,4)) for S in (1,3)))
