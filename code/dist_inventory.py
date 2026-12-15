"""Inventory of the batch distillation record (Arweiler et al., Zenodo 10.5281/zenodo.17395544): for every ternary NMR
run, number of spectra, sampling spacing, first logged confirmed-anomaly onset and its category and cause.
Reads ../data/Batch_Distillation_Plant_M-202210. Output: inventory.pkl"""
import glob, yaml, pandas as pd, os, datetime as dt, ast
def onset_list(hb):
    if isinstance(hb, list): v = hb
    else:
        s = str(hb); v = ast.literal_eval(s) if s.startswith('[') else [s]
    return [dt.time.fromisoformat(str(x)) for x in v]
BASE = '../data/Batch_Distillation_Plant_M-202210/'
rows = []
for f in sorted(os.path.relpath(g, BASE) for g in glob.glob(BASE + '08_NMR_Composition/tabular/batch_dist_ternary_*/*/*.csv')):
    sysn, op, ex = f.split('/')[2], f.split('/')[3], os.path.basename(f)[:-4]
    d = pd.read_csv(BASE + f); t = pd.to_datetime(d.File.str.extract(r'(\d{8}-\d{6})')[0], format='%Y%m%d-%H%M%S')
    y = f'00_Timeseries_Label_Anomaly_Metadata/Operation/{sysn}/{op}/{ex}.yaml'; on = None; cause = None; cat = None; nevents = 0
    if os.path.exists(BASE + y):
        m = yaml.safe_load(open(BASE + y)) or {}
        an = [a for a in (m.get('anomalies') or []) if a.get('class') == 'ConfirmedAnomaly']
        if an:
            ons = sorted(pd.Timestamp.combine(t.iloc[0].date(), x) for a in an for x in onset_list(a['hasBeginning']))
            on = ons[0]; nevents = len(ons); cause = (an[0].get('PerturbationMode') or {}).get('label'); cat = an[0].get('hasCategory')
    rows.append(dict(sys=sysn.replace('batch_dist_ternary_', ''), op=op[-3:], ex=ex, n=len(d), dt=round(t.diff().dt.total_seconds().median() / 60, 2),
                     start=t.iloc[0], onset=on, pre=None if on is None else int((t < on).sum()), events=nevents, cat=cat, cause=cause, file=f))
R = pd.DataFrame(rows); R.to_pickle('inventory.pkl')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(R.drop(columns=['file', 'start', 'onset']).to_string())
