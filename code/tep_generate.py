"""Generate Tennessee Eastman analyser data (XMEAS 21-41) with the modified simulator in ../tep_simulator.
Writes ../data/tep/{phaseI,incontrol,faultNN}.npz: 5 Phase I runs of 50 h, 100 in-control runs of 200 h and 100 runs
of 48 h per fault IDV(1)-IDV(20) with onset at 8 h; one seed per run. Input of all three-analyser scripts."""
import numpy as np, subprocess, os, tempfile, sys
from concurrent.futures import ProcessPoolExecutor
EXE=os.path.abspath("../tep_simulator/tesim")
os.makedirs("../data/tep", exist_ok=True)
def one(args):
    seed,flt,hours,onset_h=args
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([EXE],input=f"{seed}.D0 {flt} {int(hours*3600)} {int(onset_h*3600)}\n",
                       cwd=d,capture_output=True,text=True,check=True)
        parts=[np.loadtxt(os.path.join(d,f"TE_data_me{k:02d}.dat")).reshape(-1,4 if k<11 else 1) for k in (6,7,8,9,10,11)]
    return np.hstack(parts).astype(np.float32)  # XMEAS 21..41
def batch(name,jobs):
    with ProcessPoolExecutor() as ex: res=list(ex.map(one,jobs))
    np.savez_compressed(name,X=np.stack(res),seeds=np.array([j[0] for j in jobs]),fault=jobs[0][1],onset_h=jobs[0][3])
    print(name,np.stack(res).shape,flush=True)
rng=np.random.default_rng(20261130)
def seeds(n): return [int(s) for s in rng.integers(10**8,9*10**9,n)]
batch("../data/tep/phaseI.npz",[(s,0,50,1e6) for s in seeds(5)])
batch("../data/tep/incontrol.npz",[(s,0,200,1e6) for s in seeds(100)])
for f in range(1,21):
    batch(f"../data/tep/fault{f:02d}.npz",[(s,f,48,8) for s in seeds(100)])
