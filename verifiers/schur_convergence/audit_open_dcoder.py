"""Offline CPU diagnostic. One trajectory, no latency or quality inference."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
import argparse
import hashlib
from pathlib import Path
import runpy
import torch
from tokenizers import Tokenizer

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Directory holding the quantized checkpoint and tokenizer")
    args = parser.parse_args()
    release = args.model_dir.resolve()
    runner = REPO / "dllm/run_open_dcoder.py"
    if runner.read_bytes() != (release / runner.name).read_bytes():
        raise RuntimeError("runner drift")
    with (release / 'model_q4_pcwsc_vb.safetensors').open('rb') as f:
        print("weights", hashlib.file_digest(f, 'sha256').hexdigest())
    ns = runpy.run_path(str(runner))
    ns["Model"].__init__.__globals__["ROOT"] = release
    tok = Tokenizer.from_file(str(release / 'tokenizer.json'))
    frames = []
    layers = [0, 1, 6, 12, 23]
    class Tap(ns["Model"]):
        patch = None
        def forward(self, ids, positions):
            frames.append(dict(ids=ids.clone(), pos=positions.clone()))
            z = super().forward(ids, positions)
            frames[-1]["z"] = z
            return z

        def linear(self, x, name):
            y = super().linear(x, name)
            if name.endswith((".k_proj", ".v_proj")):
                layer = int(name.split(".")[2])
                if layer in layers:
                    kind = name[-6]
                    frames[-1][layer,kind] = y
                    frames[-1][layer,'x'] = x
                    if self.patch is not None and layer == self.patch[0]:
                        rows = self.patch[1]
                        y = y.clone()
                        y[rows] = frames[0][layer,kind][rows]
            return y

    def context(prompt):
        return tok.encode(prompt, add_special_tokens=False).ids

    def strips(w, train, x):
        # Route score only. Stop before packing or residual fitting.
        rms, order = train.square().mean(0).sqrt().clamp_min(1e-6).sort(descending=True, stable=True)
        mag = w.T[order].abs()
        gamma = mag.mean()*1.5
        for _ in range(5):
            keep = mag > gamma/2
            gamma = mag[keep].mean()
        mass = rms.square().view(64,-1)
        g = gamma*((keep.sum(1).view(64,-1)*mass).sum(1)/mass.sum(1)).sqrt()
        ids = (x[:,order].reshape(len(x),64,-1).norm(dim=2)*g).argsort(dim=1,descending=True,stable=True)
        return ids[:,:14].sort(dim=1).values

    @torch.inference_mode()
    def audit():
        model = Tap(False)
        ns["generate"](model,context("def cube(x):\n    return"),"dssc",1,.4,23600)
        cal = frames.pop()
        prompt = context("def add(a, b):\n    return")
        ns["generate"](model,prompt,"dssc",2,.4,23600)
        a,b = frames
        same = a["ids"] == b["ids"]
        idx = torch.where(same)[0]
        print("prompt",prompt,"rows",len(same),"open",len(a['pos']),len(b['pos']),"changed",torch.where(~same)[0].tolist())
        print("layer unique_routes_t0,t1 unchanged_route_count/same_id changed_K_same_id K_delta_rank@1e-4rel tail_energy_after_8")
        for l in layers:
            w = model.weights[f'model.layers.{l}.self_attn.k_proj.weight']
            u,v = (strips(w,cal[l,'x'],f[l,'x']) for f in (a,b))
            delta = (a[l,'k']-b[l,'k'])[idx].double()
            s = torch.linalg.svdvals(delta)
            tail = float(s[8:].square().sum()/s.square().sum()) if s[0] else 0.
            print(l,len(u.unique(dim=0)),len(v.unique(dim=0)),int((u[idx]==v[idx]).all(1).sum()),len(idx),
                  int((delta!=0).any(1).sum()),int((s>s[0]*1e-4).sum()),format(tail,'.7g'))
        # Patch exactly half the unchanged rows at a single layer. Recompute everything downstream.
        rows = idx[:len(idx)//2]
        perm = idx[torch.randperm(len(idx),generator=torch.Generator().manual_seed(327))[:len(rows)]]
        print("cache_layer selection count max_abs_logit_change top1_changes")
        for layer in (0,12):
            for label, which in [('first',rows),('shuffled',perm)]:
                model.patch = layer, which
                z = model.forward(b['ids'],b['pos'])
                print(layer,label,len(which),float((b['z']-z).abs().max()),int((b['z'].argmax(1)!=z.argmax(1)).sum()))
                frames.pop()
    audit()


if __name__ == "__main__":
    main()
