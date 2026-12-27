"""Fixed heterogeneous-model and month-blocked sensitivity analyses.

These post-primary analyses describe model-family and seasonal sensitivity.
They do not infer independent suppliers or a prospective deployment study.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from prepare_information_views import SPECS, make_model, simplex_brier_weights
from policy_audit import census_extrema, json_ready
from run_policy_study import audit_trial
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/extensions/models'
SEEDS=[27101,27102,27103,27104,27105]

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(json_ready(obj),indent=2,allow_nan=False)+'\n')

def model(group,j,seed,heterogeneous):
    if not heterogeneous or j==3:return make_model(group,seed)
    transforms=[]
    if group['numeric']:
        transforms.append(('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),group['numeric']))
    if group['categorical']:
        transforms.append(('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),group['categorical']))
    pre=ColumnTransformer(transforms,remainder='drop',sparse_threshold=0)
    if j==0:est=LogisticRegression(C=1.,max_iter=2000,solver='lbfgs',random_state=seed)
    elif j==1:est=RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=10,max_features='sqrt',n_jobs=1,random_state=seed)
    else:est=MLPClassifier(hidden_layer_sizes=(32,),activation='relu',solver='adam',alpha=.001,max_iter=400,early_stopping=False,random_state=seed)
    return Pipeline([('transform',pre),('classifier',est)])

def one(dataset,seed,mode):
    folder=OUT/'runs'/f'{dataset}_{seed}_{mode}'
    if (folder/'summary.json').exists():return json.loads((folder/'summary.json').read_text())
    folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    spec=SPECS[dataset];df=pd.read_csv(ROOT/'data/new_benchmarks'/dataset/'processed/analysis_table.csv')
    x=df.drop(columns=['original_row_id','predictor_group_id','outcome']).copy(); y=df.outcome.to_numpy(dtype=int)
    for group in spec['groups']:
        for column in group['categorical']:x[column]=x[column].astype(str)
    if mode=='heterogeneous_grouped':
        original=np.load(ROOT/'data/new_benchmarks'/dataset/'processed'/f'split_{seed}'/'predictions.npz')
        roles=original['roles'].copy();assert np.array_equal(df.original_row_id,original['original_row_id'])
    else:
        month=df.Month.astype(str)
        roles=np.full(len(df),-1,dtype=int)
        roles[month.isin(['Feb','Mar','May','June','Jul','Aug'])]=0
        roles[month.isin(['Sep','Oct'])]=1
        roles[month.isin(['Nov','Dec'])]=2
        assert np.all(roles>=0)
    groups=df.predictor_group_id.to_numpy(); cross=pd.DataFrame({'g':groups,'role':roles}).groupby('g').role.nunique().max()
    assert cross==1
    train,val,evaluation=(np.flatnonzero(roles==k) for k in range(3))
    p=np.empty((len(df),len(spec['groups']),2));records=[]
    for j,g in enumerate(spec['groups']):
        fitted=model(g,j,seed*10+j,mode!='hgb_month_blocked')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');fitted.fit(x.iloc[train],y[train]);p[:,j]=fitted.predict_proba(x)
        assert list(fitted.classes_)==[0,1]
        joblib.dump(fitted,folder/f'model_{j}.joblib',compress=3)
        records.append({'source':g['name'],'estimator':type(fitted.named_steps['classifier']).__name__,
            'warnings':[str(a.message) for a in caught],'trained_rows':len(train)})
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1 and np.allclose(p.sum(axis=2),1)
    w,fusion=simplex_brier_weights(p[val,:,1],y[val]);names=[g['name'] for g in spec['groups']]
    np.savez_compressed(folder/'predictions.npz',predictions=p,y=y,roles=roles,weights=w,
        weights_raw=fusion['raw_simplex_weights'],original_row_id=df.original_row_id.to_numpy(),
        predictor_group_id=groups,source_names=np.asarray(names))
    pe,ye=p[evaluation],np.eye(2)[y[evaluation]]
    base=[]
    for j,name in enumerate(names+['fusion']):
        z=pe[:,j,1] if j<len(names) else pe[:,:,1]@w
        base.append({'source':name,'brier':float(np.mean((z-y[evaluation])**2)),
            'accuracy':float(accuracy_score(y[evaluation],z>=.5)),'auc':float(roc_auc_score(y[evaluation],z)),
            'weight':float(w[j]) if j<len(names) else None})
    census=[]
    for j,name in enumerate(names):
        c=census_extrema(pe,ye,w,j)
        census.append({'source':j,'source_name':name,**c})
    audits=[]
    mode_idx=['heterogeneous_grouped','hgb_month_blocked','heterogeneous_month_blocked'].index(mode)
    for fraction in [.5,.8,.95]:
        for rep in [0,1]:
            maskseed=5200000+seed*100+mode_idx*10000+int(fraction*100)*10+rep
            result=audit_trial(pe,ye,w,maskseed,fraction,
                {'dataset':dataset,'seed':seed,'mode':mode,'repetition':rep},max_splits=16)
            dump(folder/f'audit_{int(fraction*100)}_{rep}.json',result);audits.extend(result['rows'])
    summary={'dataset':dataset,'seed':seed,'mode':mode,'role_counts':[len(train),len(val),len(evaluation)],
        'role_positive_counts':[int(y[i].sum()) for i in [train,val,evaluation]],'cross_role_profiles':int(cross-1),
        'models':records,'fusion':fusion,'baselines':base,'census':census,'audit_rows':audits,
        'seconds':time.perf_counter()-start,'evaluation_labels_used_to_select_models_or_fusion':False}
    dump(folder/'summary.json',summary);print(f'Finished {dataset} {seed} {mode}',flush=True);return summary

def main():
    tasks=[(d,s,'heterogeneous_grouped') for d in ['iranian_churn','online_shoppers'] for s in SEEDS]
    tasks.extend([('online_shoppers',27101,'hgb_month_blocked'),('online_shoppers',27101,'heterogeneous_month_blocked')])
    protocol={'date':'2026-12-27','status':'supplemental sensitivity protocol specified after primary evaluation and before these runs; not public preregistration',
        'tasks':tasks,'groups_and_exclusions':'unchanged primary feature views and exclusions',
        'heterogeneous_source_assignment':['LogisticRegression(C=1,max_iter=2000)','RandomForest(200 trees,depth8,leaf10,max_features=sqrt)','MLP(32 ReLU units,alpha .001,400 iterations,no early stopping)','primary HGB if a fourth source exists'],
        'preprocessing':'training-only median imputation and standardization; one-hot categories for LR/RF/MLP; original HGB preprocessing',
        'fusion':'validation-only simplex Brier minimizer mixed with 20 percent uniform, unchanged',
        'month_roles':{'train':['Feb','Mar','May','June','Jul','Aug'],'validation':['Sep','Oct'],'evaluation':['Nov','Dec']},
        'month_scope':'seasonal month-block sensitivity; no individual dates, no prospective deployment claim',
        'audit_fractions':[.5,.8,.95],'masks_per_fraction':2,'max_splits':16,'alpha':.05,
        'model_warning_policy':'retain convergence warnings and fixed predictions without rerunning or choosing successful fits',
        'core_sha256':hashlib.sha256((ROOT/'research/policy_audit.py').read_bytes()).hexdigest()}
    OUT.mkdir(parents=True,exist_ok=True)
    # JSON serialization normalizes task tuples to lists.
    normalized=json.loads(json.dumps(protocol))
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==normalized
    else:dump(OUT/'protocol.json',normalized)
    with threadpool_limits(1):results=[one(*task) for task in tasks]
    audits=pd.DataFrame([a for r in results for a in r['audit_rows']]);audits.to_csv(OUT/'audit_results.csv',index=False)
    census_rows=[];base_rows=[]
    for r in results:
        key={k:r[k] for k in ['dataset','seed','mode']}
        for c in r['census']:census_rows.append({**key,**{k:v for k,v in c.items() if not isinstance(v,(list,dict))}})
        base_rows.extend([{**key,**b} for b in r['baselines']])
    pd.DataFrame(census_rows).to_csv(OUT/'census_results.csv',index=False);pd.DataFrame(base_rows).to_csv(OUT/'baseline_results.csv',index=False)
    aggregates=audits.groupby('mode').agg(evaluations=('source','size'),necessity=('all_policy_positive','sum'),replacement=('robust_replacement','sum'),unresolved=('unresolved','sum'),wrong_necessity=('wrong_necessity','sum'),wrong_replacement=('wrong_replacement','sum')).reset_index()
    aggregates.to_csv(OUT/'summary.csv',index=False)
    dump(OUT/'summary.json',{'complete':len(results)==12,'systems':len(results),'source_census_cases':len(census_rows),
        'audit_source_cases':len(audits),'aggregates':aggregates.to_dict('records'),
        'warnings':[{'dataset':r['dataset'],'seed':r['seed'],'mode':r['mode'],'source':m['source'],'warnings':m['warnings']} for r in results for m in r['models'] if m['warnings']],
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print(aggregates.to_string(index=False),flush=True)
if __name__=='__main__':main()
