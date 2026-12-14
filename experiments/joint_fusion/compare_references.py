"""Paired comparison of both complete joint fits against the strongest prior base."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bigfive.post_embeddings import atomic_json,fingerprint
from experiments.semantic_mil.engine import ROOT,dataset
from experiments.semantic_mil.analysis import atomic_csv
from experiments.joint_fusion.run import DEFAULT_OUTPUT,bootstrap_scores,comparison


def main():
    output=DEFAULT_OUTPUT;data=dataset(ROOT)
    if not json.loads((output/'complete.json').read_text())['complete']:
        raise ValueError('Main joint-fusion study is incomplete')
    source=ROOT/'experiments/results/semantic_mil_v1/fusion/luar__shared/pred_oof.npy'
    predictions={'previous_current_shared':np.load(source)}
    sources={str(source):fingerprint(source)['sha256']}
    for anchor in ['original','current_shared']:
        for mode in ['global','trait']:
            name=f'{anchor}__{mode}__all';path=output/'models'/name/'pred_oof.npy'
            predictions[name]=np.load(path);sources[str(path)]=fingerprint(path)['sha256']
    with threadpool_limits(limits=4):
        boot=bootstrap_scores(data['y'],predictions,data['folds'],2000,20261125)
        rows=[comparison(name,'previous_current_shared',data['y'],predictions,boot,data['folds'])
              for name in predictions if name!='previous_current_shared']
    frame=pd.DataFrame(rows);atomic_csv(output/'comparison_to_current.csv',frame)
    atomic_json(output/'comparison_to_current_manifest.json',{
        'sources':sources,'code':fingerprint(Path(__file__)),
        'bootstrap_repetitions':2000,'seed':20261125,'models_refitted':False,
        'resampling':'paired author, stratified original outer fold'})
    lines=['# Comparación de las fusiones conjuntas con la referencia previa más fuerte','',
           'Referencia: TF-IDF + estilometría + LUAR Shared. Diferencias candidato menos referencia; negativo favorece al candidato. Bootstrap pareado por autor, estratificado por fold, con modelos OOF fijos.','',
           '| Modelo | Δ medio | IC95 medio | Δ global | Folds mejorados |',
           '| --- | ---: | --- | ---: | ---: |']
    for row in rows:
        lines.append(f'| {row["candidate"]} | {row["delta_RMSE_medio"]:+.6f} | '
                     f'[{row["medio_CI95_low"]:+.6f}, {row["medio_CI95_high"]:+.6f}] | '
                     f'{row["delta_RMSE_global"]:+.6f} | {row["folds_improved"]}/5 |')
    lines+=['','Esta comparación es exploratoria: conserva la selección histórica de familias y no utiliza etiquetas de test.']
    (output/'COMPARISON_TO_CURRENT.md').write_text('\n'.join(lines)+'\n')
    report=output/'REPORT.md'
    marker='\n## Comparación suplementaria con la referencia previa más fuerte\n'
    text=report.read_text().split(marker)[0]
    section='\n'.join(lines[2:])
    report.write_text(text+marker+'\nGenerado por `experiments.joint_fusion.compare_references`, con su manifiesto de fuentes separado.\n\n'+section+'\n')
    print(frame[['candidate','delta_RMSE_medio','medio_CI95_low','medio_CI95_high','folds_improved']].to_string(index=False))


if __name__=='__main__':main()
