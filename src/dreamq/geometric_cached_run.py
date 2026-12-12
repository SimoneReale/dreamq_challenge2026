"""Run the unmodified geometric_difference.compute_g on cached kernels."""
from datetime import datetime
from pathlib import Path
import argparse,fcntl,json,logging,os,resource,signal,subprocess,sys,time
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from dreamq.pgk2_targeted import now
from dreamq.residual_quantum_kernel.checkpoints import atomic_json,atomic_csv,completed
from dreamq.utils import file_digest

sys.path.insert(0,str(Path('geometric_difference').resolve()))
from projected_quantum_kernel import compute_g,get_pqk_matrix

LOG=logging.getLogger(__name__)
PQK=Path('artifacts/marco_pqk37/pqk_distance_cache')
TANIMOTO=Path('artifacts/pgk2_retune_3h/kernels/380d263a854161f8b8168ad3c39fdaaef81bcbf2f12db349761304893b9f6df2_morgan2.npy')
GAMMAS=[.001,1/111,.1]


def preflight(root):
    a=pd.read_csv('artifacts/marco_pqk37/population.csv',dtype={'compound_id':str});b=pd.read_csv('artifacts/residual_branches/population.csv',dtype={'compound_id':str})
    columns=['compound_id','structure_id','label']
    if not a[columns].astype(str).equals(b[columns].astype(str)):raise ValueError('Cached population order/identity mismatch')
    if not completed(PQK):raise ValueError('PQK distance cache checksum missing')
    old=np.load(TANIMOTO,mmap_mode='r');dist=np.load(PQK/'squared_distances.npy',mmap_mode='r');n=len(a)
    if old.shape!=(n,n) or dist.shape!=(n,n):raise ValueError('Cached matrix shapes do not match populations')
    # Validate that the Morgan cache matches this ordered population, independently.
    from marco.config import load_config
    from marco.inputs import input_banks
    from dreamq.residual_quantum_kernel.tanimoto import tanimoto_kernel
    fp,_,_=input_banks(b,load_config('configs/pgk2_v2.yaml'));probe=np.unique(np.linspace(0,n-1,64,dtype=int))
    np.testing.assert_allclose(old[np.ix_(probe,probe)],tanimoto_kernel(fp[probe],fp[probe]),rtol=0,atol=5e-8)
    config=Path('artifacts/marco_pqk37/feature_cache.json');feature=json.loads(config.read_text());feature_root=Path(feature['path'])
    if feature['rows']!=n or feature['columns']!=111:raise ValueError('PQK feature cache shape metadata mismatch')
    atomic_json(root/'sources.json',dict(tanimoto=str(TANIMOTO),tanimoto_dtype=str(old.dtype),tanimoto_sha256=file_digest(TANIMOTO),
        pqk_distance=str(PQK/'squared_distances.npy'),pqk_distance_dtype=str(dist.dtype),pqk_distance_sha256=file_digest(PQK/'squared_distances.npy'),
        pqk_source_features=str(feature_root),pqk_qubits=37,pqk_layers=1,pqk_observables='111 per-molecule XYZ expectation values',
        n=n,population_order='compound_id, structure_id, label checked exact same order',tanimoto_probe_rows=probe,
        geometric_code='geometric_difference/projected_quantum_kernel.py::compute_g, imported without modification',
        source_code_sha256=file_digest('geometric_difference/projected_quantum_kernel.py'),
        pqk_kernel='exp(-gamma * cached squared XYZ distance), equivalent to original get_pqk_matrix',
        eps=1e-7,sampling_seed=6201,gammas=GAMMAS,full_gamma=.001,
        gamma_rationale='0.001 most often selected standalone; 0.1 most often selected residual; 1/111 original default get_pqk_matrix',
        warning='Directed geometric difference, sensitive to epsilon, gamma, sample size, kernel scaling, numeric precision; no evidence by itself of quantum advantage.'))
    return a,old,dist


def run_case(root,kc,kq,indices,n,gamma,eps,reverse=False,verify=False):
    started=time.monotonic();a=np.asarray(kc[np.ix_(indices,indices)],dtype=np.float64)
    distance=np.asarray(kq[np.ix_(indices,indices)],dtype=np.float64);q=np.exp(-gamma*distance);del distance
    if not np.isfinite(a).all() or not np.isfinite(q).all():raise ValueError('Nonfinite kernel')
    if not np.allclose(a,a.T,atol=1e-6) or not np.allclose(q,q.T,atol=1e-10):raise ValueError('Nonsymmetric kernel')
    first,second=(q,a) if reverse else (a,q);direction='pqk_to_tanimoto' if reverse else 'tanimoto_to_pqk'
    atomic_json(root/'status.json',dict(state='computing',size=n,gamma=gamma,eps=eps,direction=direction,started_at=now(),method='original compute_g'))
    LOG.info('START n=%d gamma=%.9g eps=%g %s',n,gamma,eps,direction)
    g=float(compute_g(first,second,eps=eps));result=dict(n=n,gamma=gamma,eps=eps,direction=direction,g=g,
        seconds=time.monotonic()-started,method='unmodified geometric_difference.projected_quantum_kernel.compute_g',dtype_classical_cache=str(kc.dtype),
        random_subset=n<len(kc),maximum_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if verify:
        b=first+eps*np.eye(n);lam=eigh(second,b,subset_by_index=[n-1,n-1],eigvals_only=True,check_finite=False)[0]
        result['independent_generalized_eigenvalue_g']=float(np.sqrt(max(lam,0)))
        result['absolute_difference']=abs(result['independent_generalized_eigenvalue_g']-g)
        result['min_eigenvalue_classical_plus_eps']=float(eigh(b,subset_by_index=[0,0],eigvals_only=True,check_finite=False)[0])
    if not np.isfinite(g):raise ValueError('Nonfinite geometric difference')
    LOG.info('DONE n=%d gamma=%g eps=%g %s g=%.10g %.1fs',n,gamma,eps,direction,g,result['seconds'])
    target=root/'results';target.mkdir(exist_ok=True);name=f'n{n}_g{gamma:.9g}_eps{eps:g}_{direction}.json';atomic_json(target/name,result)
    return result


def worker(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.worker.lock').open('a') as lock,threadpool_limits(limits=1):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);population,kc,kq=preflight(root);rng=np.random.default_rng(6201);permutation=rng.permutation(len(population))
        pd.DataFrame(dict(row_index=permutation,compound_id=population.iloc[permutation].compound_id.to_numpy())).to_csv(root/'sample_order.csv',index=False)
        plan=[]
        for n in [128,512,1024]:
            for gamma in GAMMAS:
                plan.append((n,gamma,1e-7,False,n<=512))
            plan.append((n,.001,1e-7,True,n<=512))
            plan.append((n,.001,1e-5,False,n<=512))
        # Full population is deliberately last, and uses the exact original dense routine.
        plan.append((len(population),.001,1e-7,False,False))
        atomic_json(root/'plan.json',dict(created_at=now(),jobs=[dict(n=n,gamma=g,eps=e,reverse=r,verify=v) for n,g,e,r,v in plan],
            full_matrix_note='Dense inverse, square root and eigensolver are O(n^3); the full calculation can take substantially longer than subsets.',
            resource='one BLAS thread, CPU niceness10, minimum 6GiB available RAM checked before each case; no GPU'))
        for n,gamma,eps,reverse,verify in plan:
            available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
            if available<6*1024**3:raise RuntimeError('Less than 6 GiB RAM available; completed results retained')
            idx=np.sort(permutation[:n]);run_case(root,kc,kq,idx,n,gamma,eps,reverse,verify)
            paths=sorted((root/'results').glob('*.json'));atomic_csv(root/'results.csv',pd.DataFrame([json.loads(p.read_text()) for p in paths]))
        atomic_json(root/'status.json',dict(state='complete',jobs=len(plan),finished_at=now(),max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='artifacts/geometric_difference_pqk');args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    try:worker(args)
    except Exception as error:
        LOG.exception('Stopped; completed cases preserved');root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'status.json',dict(state='failed',error=repr(error),updated_at=now()));raise


if __name__=='__main__':main()
