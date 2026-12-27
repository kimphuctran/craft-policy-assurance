"""Generate the worked certificate and compact supplemental summary tables."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from policy_audit import removal_weights
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/extensions/reporting';OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})


def worked_certificate_figure(record):
    """Render the saved audit record at manuscript text width."""
    with plt.rc_context({'font.size':10.5,'axes.labelsize':10.5,
                         'xtick.labelsize':10.5,'ytick.labelsize':10.5}):
        fig=plt.figure(figsize=(6.25,4.85))
        gs=fig.add_gridspec(2,1,height_ratios=[1.05,1.3],hspace=.28)
        top=fig.add_subplot(gs[0]);top.set_axis_off()
        top.text(0,1,'Account-context source: replacement within tolerance',fontsize=12,
                 va='top',color='#173d5c')
        top.text(0,.78,f"{record['dataset']} · partition {record['partition']} · mask {record['mask_seed']}")
        top.text(0,.58,f"Evidence: {record['verified_outcomes']} of {record['cohort_size']} outcomes verified; audit α = {record['audit_alpha']:.2f}")
        top.text(0,.38,'Scope: frozen cohort; all redistributions of the removed mass; τ = 0')
        after=record['executable_weights']
        top.text(0,.18,'Executable weights: usage %.6f; service issues %.6f; account 0'%(
            after['usage_activity'],after['service_issues']))
        ax=fig.add_subplot(gs[1])
        labels=['Uniform redistribution','Proportional redistribution','Certified replacement']
        keys=['uniform_rule_interval','proportional_rule_interval','replacement_interval']
        colors=['#555f69','#858b91','#17665a']
        for i,(label,key,col) in enumerate(zip(labels,keys,colors)):
            lo,hi=record[key];y=2-i
            ax.hlines(y,lo,hi,color=col,lw=2.5)
            ax.plot([lo,hi],[y,y],'|',color=col,ms=9)
            ax.text((lo+hi)/2,y+.16,f'[{lo:.2e}, {hi:.2e}]',ha='center',va='bottom',
                    fontsize=10.5,color=col)
        ax.axvline(0,color='#9c3d35',ls='--',lw=1)
        ax.set_yticks([2,1,0],labels)
        ax.set_ylim(-.45,2.55);ax.set_xlim(-.00092,.00107)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value*1e3:.2f}'))
        ax.set_xlabel(r'Removal loss − incumbent loss ($\times 10^{-3}$)')
        ax.grid(axis='x',alpha=.15)
        fig.subplots_adjust(left=.34,right=.98,top=.96,bottom=.12)
        top.set_position([.03,.60,.94,.36])
        metadata={'Title':'An audited source-removal record','Author':'','Creator':'Matplotlib',
                  'CreationDate':None,'ModDate':None}
        fig.savefig(ROOT/'figures/fig_worked_certificate.pdf',metadata=metadata)
        fig.savefig(ROOT/'figures/fig_worked_certificate.png',dpi=180)
        plt.close(fig)


def main():
    path=ROOT/'results/recorded_runs/iranian_churn_27101_80_00.json'
    run=json.loads(path.read_text());row=run['rows'][2];d=run['details'][2]
    z=np.load(ROOT/'data/new_benchmarks/iranian_churn/processed/split_27101/evaluation.npz')
    w=z['weights'];after=removal_weights(w,2,np.asarray(d['replacement']['policy']))
    record={'decision':'replacement within declared tolerance','source':'account_context','dataset':'Iranian Churn','partition':27101,
        'cohort_size':row['n'],'verified_outcomes':row['n_verified'],'mask_seed':row['mask_seed'],
        'loss':'half-vector-Brier','tolerance':0.0,'audit_alpha':.05,
        'inference_scope':'declared recorded cohort and frozen mixture; no guarantee on a new cohort',
        'policy_family':'all redistributions of removed mass; original survivor weights retained',
        'incumbent_weights':dict(zip(z['source_names'].tolist(),w.tolist())),
        'executable_weights':dict(zip(z['source_names'].tolist(),after.tolist())),
        'redistribution':{'usage_activity':1.0,'service_issues':0.0},
        'uniform_rule_interval':[d['fixed']['uniform']['lower'],d['fixed']['uniform']['upper']],
        'proportional_rule_interval':[d['fixed']['proportional']['lower'],d['fixed']['proportional']['upper']],
        'replacement_interval':[d['replacement']['lower'],d['replacement']['upper']],
        'necessity_lower':d['necessity']['lower'],'necessity_upper':d['necessity']['upper'],
        'rounding_note':'Unrounded numbers determine decisions; displayed numbers are descriptive.',
        'record_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    # Complete-reference outcomes and retrospectively known effects are omitted.
    (OUT/'worked_certificate.json').write_text(json.dumps(record,indent=2)+'\n')
    worked_certificate_figure(record)
    # Compact model-sensitivity table, including the fixed seasonal split sizes.
    modeldir=ROOT/'results/extensions/models';rows=[]
    for p in sorted((modeldir/'runs').glob('*/summary.json')):
        r=json.loads(p.read_text());b=[v for v in r['baselines'] if v['source']=='fusion'][0]
        rows.append({'dataset':r['dataset'],'seed':r['seed'],'mode':r['mode'],'train':r['role_counts'][0],
            'validation':r['role_counts'][1],'evaluation':r['role_counts'][2],'brier':b['brier'],
            'accuracy':b['accuracy'],'auc':b['auc'],'warning_count':sum(len(v['warnings']) for v in r['models'])})
    pd.DataFrame(rows).to_csv(modeldir/'systems.csv',index=False)
    lines=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{Supplemental model and seasonal sensitivity. Each grouped row summarizes five original partitions; the month-block rows use February--August for fitting, September--October for validation, and November--December for evaluation. Counts refer to six masks per system at three verification fractions. No certificate error was observed on its target cohort.}',r'\label{tab:model_sensitivity}',r'\begin{tabular}{@{}llrrrrr@{}}',r'\toprule',r'System & Archive & Half-Brier & AUC & Necessary & Replace & Unresolved\\',r'\midrule']
    audits=pd.read_csv(modeldir/'audit_results.csv');sys=pd.DataFrame(rows)
    for mode,dataset,label in [('heterogeneous_grouped','iranian_churn','Mixed models'),('heterogeneous_grouped','online_shoppers','Mixed models'),('hgb_month_blocked','online_shoppers','HGB / months'),('heterogeneous_month_blocked','online_shoppers','Mixed / months')]:
        ss=sys[(sys['mode']==mode)&(sys.dataset==dataset)];aa=audits[(audits['mode']==mode)&(audits.dataset==dataset)]
        name='Churn' if dataset=='iranian_churn' else 'Shoppers'
        lines.append(f'{label} & {name} & {ss.brier.mean():.4f} & {ss.auc.mean():.3f} & {int(aa.all_policy_positive.sum())} & {int(aa.robust_replacement.sum())} & {int(aa.unresolved.sum())}'+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    (ROOT/'manuscript/tables/tab_model_sensitivity.tex').write_text('\n'.join(lines)+'\n')
    diagnostics=pd.read_csv(ROOT/'results/extensions/ambiguity/results.csv')
    summary={'min_robust_lower':float(diagnostics.lower.min()),'max_L_upper':float(diagnostics.primary_L_upper.max()),
        'max_V_gap':float((diagnostics.upper-diagnostics.lower).max()),'unresolved_cases':len(diagnostics),
        'reference_valid':int(diagnostics.reference_valid.sum()),'model_systems':rows,'worked_record':record}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['worked_record','model_systems']},indent=2))
if __name__=='__main__':main()
