"""Descriptive, predeclared paired screens; never a quantum-advantage claim."""
from pathlib import Path
import json
import pandas as pd
from dreamq.residual_quantum_kernel.checkpoints import atomic_csv


def summarize(root,jobs):
    rows=[]
    for job in jobs:
        directory=Path(job['config']['artifact_dir'])
        if not (directory/'matched_contrasts.csv').exists():continue
        contrasts=pd.read_csv(directory/'matched_contrasts.csv')
        activity=pd.read_csv(directory/'quantum_activity.csv')
        choices=pd.read_csv(directory/'selector_choices.csv').rename(columns={'selector':'model'})
        activity=pd.concat([activity,choices[['seed','strategy','fold','model','active_ZZ']]],ignore_index=True)
        contrasts=contrasts.merge(activity,on=['seed','strategy','fold','model'],how='left')
        preflight=json.loads((directory/'preflight.json').read_text())
        for (strategy,model,reference),part in contrasts.groupby(['strategy','model','reference']):
            seed_means=part.groupby('seed').delta_AP.mean()
            expected=sum(r['strategy']==strategy for r in preflight['splits'])
            active=int(part.active_ZZ.fillna(False).sum())
            passed=(len(part)==expected and seed_means.size>=5 and
                    (seed_means>0).sum()>=4 and part.delta_AP.mean()>=.002 and
                    part['delta_hits@100'].mean()>=0 and active>0)
            rows.append({'experiment':job['name'],'strategy':strategy,'model':model,'reference':reference,
                'delta_AP':part.delta_AP.mean(),'delta_hits@100':part['delta_hits@100'].mean(),
                'positive_seeds':int((seed_means>0).sum()),'seeds':seed_means.size,'folds':len(part),
                'expected_folds':expected,'active_ZZ_folds':active,'descriptive_screen_pass':bool(passed)})
    columns=['experiment','strategy','model','reference','delta_AP','delta_hits@100','positive_seeds',
             'seeds','folds','expected_folds','active_ZZ_folds','descriptive_screen_pass']
    result=pd.DataFrame(rows,columns=columns)
    atomic_csv(root/'quantum_evidence.csv',result)
    lines=['# Evidenza quantum: confronto accoppiato','',
        'Schermo descrittivo predefinito: tutti i fold, almeno 5 seed, delta AP >= 0,002,',
        'delta hit@100 >= 0, AP positiva in almeno 4 seed e trattamento ZZ effettivamente attivo.',
        'Non è un test di significatività, non corregge la molteplicità e non prova vantaggio computazionale.',
        'I seed e i fold restano correlati. Un controllo a fase zero non conta come contributo ZZ.',
        'Per ciascun metodo tutti i suoi controlli dichiarati devono passare; resta necessaria conferma indipendente.','',
        '| Input | Split | Metodo | Controlli passati | Controlli | Tutti passati |',
        '|---|---|---|---:|---:|---|']
    for (experiment,strategy,model),part in result.groupby(['experiment','strategy','model']):
        count=int(part.descriptive_screen_pass.sum())
        lines.append(f'| {experiment} | {strategy} | {model} | {count} | {len(part)} | {count==len(part)} |')
    (root/'QUANTUM_EVIDENCE.md').write_text('\n'.join(lines)+'\n')
