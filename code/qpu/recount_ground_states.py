"""Recount saved majority-vote samples offline; no QPU or embedding searches."""
import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ap=argparse.ArgumentParser()
ap.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[2])
ap.add_argument('--output',type=Path,default=None)
args=ap.parse_args()
if args.output is None: args.output=args.project/'data/qpu/results/recount'
args.output.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(args.project/'code/qpu'))
import run_keccak_experiment as exp
import run_keccak_qpu as qpu

def csvrows(p):
    with p.open(newline='') as fp:return list(csv.DictReader(fp))
def save(name,rows):
    with (args.output/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

models={};observations=[]
for dataset,stage in [('main','fixed_main'),('initial_and_pilot','chain_pilot')]:
    root=args.project/'data/qpu/raw'/dataset
    logs={r['submission_id']:r for r in csvrows(root/'qpu_runs.csv')}
    paths=sorted((root/'raw_samples'/stage).rglob('*.json.gz'))
    for i,p in enumerate(paths):
        with gzip.open(p,'rt') as fp:raw=json.load(fp)
        m=raw['metadata'];form=m['formulation']
        if form not in ('DP','PP'):continue
        key=(m['lane_width'],m['rounds'],form,m['target_hash'])
        if key not in models:
            w,R,_,target=key
            theta,chi=exp.FORMULATIONS[form]
            b=exp.core.build_fixed_hash_qubo(builder_class=exp.theta.builder_for_formulation(w,theta),
                formulation=chi,target_hash=list(map(int,target)),message_bits=4*w,hash_bits=4*w,
                rounds=R,rate_bits=17*w,iota_enabled=True,round_schedule='last',first_round_index=None,
                and_penalty_weight=6,chi_penalty_weight=1,xor_penalty_weight=1,
                normalize_coefficients=False,prune_final_nonhash=True)
            assert qpu.source_graph_hash(b)==m['source_graph_hash']
            floor=-sum(c['constant'] for c in b['builder'].constraints if c['type']=='xor')
            variables=raw['majority_vote']['variables'];ix={v:j for j,v in enumerate(variables)}
            assert set(variables)==set(b['graph']['nodes'])
            coeff=np.array(list(b['qubo'].values()),dtype=np.int64)
            assert all(int(c)==c for c in b['qubo'].values()) and int(b['offset'])==b['offset']
            u=np.array([ix[a] for a,bv in b['qubo']],dtype=int)
            v=np.array([ix[bv] for a,bv in b['qubo']],dtype=int)
            models[key]=(variables,u,v,coeff,int(b['offset']),int(floor))
        variables,u,v,coeff,offset,floor=models[key]
        assert variables==raw['majority_vote']['variables']
        records=raw['majority_vote']['records']
        samples=np.asarray([r['sample'] for r in records],dtype=np.int64)
        weights=np.asarray([r['num_occurrences'] for r in records],dtype=np.int64)
        assert np.all((samples==0)|(samples==1))
        energies=(samples[:,u]*samples[:,v])@coeff+offset
        assert int(energies.min())>=floor
        n=int(weights.sum());assert n==m['reads']==250
        hits=int(weights[energies==floor].sum())
        cb=sum(r['num_occurrences']*r['chain_break_fraction'] for r in records)
        log=logs[m['submission_id']]
        assert abs(float(log['best_unnormalized_qubo_energy'])-int(energies.min()))<1e-7
        assert abs(float(log['chain_break_fraction_mean'])-cb/n)<1e-10
        observations.append(dict(dataset=dataset,stage=stage,w=m['lane_width'],R=m['rounds'],
            formulation=form,target_hash=m['target_hash'],prefactor=m['chain_strength_multiplier'],
            gauge=m['gauge_index'],reads=n,ground_state_reads=hits,ground_energy=floor,
            chain_break_sum=cb,actual_chain_strength=m['actual_chain_strength'],
            submission_id=m['submission_id'],source=p.relative_to(args.project).as_posix()))
        if (i+1)%400==0:print(dataset,i+1,'files checked',flush=True)

def aggregate(rr,identity):
    n=sum(r['reads'] for r in rr);g=sum(r['ground_state_reads'] for r in rr)
    return dict(**identity,targets=len({r['target_hash'] for r in rr}),total_reads=n,
        ground_state_reads=g,ground_state_rate_pct=100*g/n,
        mean_chain_break_pct=100*sum(r['chain_break_sum'] for r in rr)/n)

main=[r for r in observations if r['stage']=='fixed_main'];pilot=[r for r in observations if r['stage']=='chain_pilot']
assert len(main)==1576 and len(pilot)==48
target_groups=defaultdict(list);condition_groups=defaultdict(list);pilot_groups=defaultdict(list)
for r in main:
    target_groups[(r['w'],r['R'],r['formulation'],r['target_hash'])].append(r)
    condition_groups[(r['w'],r['R'],r['formulation'])].append(r)
for r in pilot:pilot_groups[(r['w'],r['R'],r['formulation'],r['prefactor'])].append(r)
targets=[]
for (w,R,f,h),rr in sorted(target_groups.items()):
    assert len(rr)==4 and {r['gauge'] for r in rr}==set(range(4))
    targets.append(aggregate(rr,dict(w=w,R=R,formulation=f,target_hash=h)))
main_summary=[];chain=[]
for (w,R,f),rr in sorted(condition_groups.items()):
    row=aggregate(rr,dict(w=w,R=R,formulation=f));pp=[r['ground_state_rate_pct'] for r in targets if (r['w'],r['R'],r['formulation'])==(w,R,f)]
    for name,value in zip(('q1','median','q3'),np.quantile(pp,[.25,.5,.75])):row['target_rate_'+name]=float(value)
    main_summary.append(row)
    chain.append(dict(w=w,R=R,formulation=f,minimum=min(r['actual_chain_strength'] for r in rr),maximum=max(r['actual_chain_strength'] for r in rr)))
pilot_summary=[]
for (w,R,f,gamma),rr in sorted(pilot_groups.items()):
    assert len(rr)==2 and {r['gauge'] for r in rr}=={0,1}
    pilot_summary.append(aggregate(rr,dict(w=w,R=R,formulation=f,prefactor=gamma)))
for row in main_summary:
    ref=next(r for r in csvrows(args.project/'data/qpu/results/table_05_qpu_main.csv') if (int(r['w']),int(r['R']),r['formulation'])==(row['w'],row['R'],row['formulation']))
    assert int(ref['ground_state_reads'])==row['ground_state_reads'] and int(ref['total_reads'])==row['total_reads']
    assert abs(float(ref['mean_chain_break_pct'])-row['mean_chain_break_pct'])<.00051
save('qpu_main_ground_state.csv',main_summary)
save('qpu_target_ground_state.csv',targets)
save('qpu_chain_strength_pilot.csv',pilot_summary)
save('qpu_chain_strength_values.csv',chain)
save('qpu_read_recount_by_submission.csv',observations)
print(json.dumps(main_summary,indent=2));print('QPU offline audit passed.',flush=True)
