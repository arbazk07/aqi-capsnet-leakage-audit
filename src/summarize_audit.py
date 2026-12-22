"""Summarize factorial audit matched runs using only the submitted raw CSV."""
import argparse, csv, math, statistics
from pathlib import Path

METRICS=("accuracy","f1_weighted","f1_macro")

def mean_sd(values):
    return (statistics.mean(values), statistics.stdev(values) if len(values)>1 else 0.0)

def load(path):
    with open(path,newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    for r in rows:
        r['seed']=int(r['seed']); r['aqi_included']=r['aqi_included'].lower()=='true'
        for k in METRICS:r[k]=float(r[k])
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--results',default='results'); a=ap.parse_args()
    root=Path(a.results); rows=load(root/'factorial_runs.csv')
    # Every seed/model/factor tuple should appear exactly once in the 2x2 design.
    lookup={(r['model'],r['seed'],r['aqi_included'],r['imputation_scope']):r for r in rows}
    effects=[]
    for model in sorted({r['model'] for r in rows}):
      for metric in METRICS:
        for scope in ('global_before_split','fit_on_train_only'):
          for seed in sorted({r['seed'] for r in rows}):
            hi=lookup[(model,seed,True,scope)][metric]; lo=lookup[(model,seed,False,scope)][metric]
            effects.append(dict(model=model,metric=metric,factor='AQI inclusion',stratum=scope,seed=seed,delta_pp=hi-lo))
        for aq in (False,True):
          for seed in sorted({r['seed'] for r in rows}):
            glob=lookup[(model,seed,aq,'global_before_split')][metric]
            train=lookup[(model,seed,aq,'fit_on_train_only')][metric]
            effects.append(dict(model=model,metric=metric,factor='Global minus train-only imputation',stratum=f'AQI included={aq}',seed=seed,delta_pp=glob-train))
        for seed in sorted({r['seed'] for r in rows}):
          g1=lookup[(model,seed,True,'global_before_split')][metric]
          t1=lookup[(model,seed,True,'fit_on_train_only')][metric]
          g0=lookup[(model,seed,False,'global_before_split')][metric]
          t0=lookup[(model,seed,False,'fit_on_train_only')][metric]
          effects.append(dict(model=model,metric=metric,factor='Interaction: AQI-by-imputation',stratum='difference of differences',seed=seed,delta_pp=(g1-g0)-(t1-t0)))
    with open(root/'factor_effects_by_seed.csv','w',newline='',encoding='utf-8') as f:
      w=csv.DictWriter(f,fieldnames=effects[0].keys()); w.writeheader(); w.writerows(effects)
    grouped={}
    for e in effects: grouped.setdefault((e['model'],e['metric'],e['factor'],e['stratum']),[]).append(e['delta_pp'])
    with open(root/'factor_effects_summary.csv','w',newline='',encoding='utf-8') as f:
      w=csv.writer(f); w.writerow(['model','metric','factor','stratum','mean_delta_pp','sd_delta_pp','n_seeds'])
      for key,vals in sorted(grouped.items()):
        m,s=mean_sd(vals); w.writerow([*key,f'{m:.3f}',f'{s:.3f}',len(vals)])
    # Tables are generated directly from the raw scores and can be included by LaTeX.
    model_order=('CapsuleNet','XGBoost')
    conditions=(('A','aqi_included','global_before_split'),('B','aqi_included','fit_on_train_only'),('C','no_aqi','global_before_split'),('D','no_aqi','fit_on_train_only'))
    agg={}
    for model in model_order:
      for label,feature,scope in conditions:
        vals=[r for r in rows if r['model']==model and r['imputation_scope']==scope and r['aqi_included']==(feature=='aqi_included')]
        agg[(label,model)]={m:mean_sd([r[m] for r in vals]) for m in ('accuracy','f1_weighted','f1_macro')}
    with open(root/'paper_results_table.tex','w',encoding='utf-8') as f:
      f.write('\\begin{table*}[t]\\centering\\caption{Matched repeated-holdout results (mean $\\pm$ sample SD, percent; three seeds).}\\label{tab:results}\\small\\begin{tabular}{llrrr}\\toprule\n')
      bs=chr(92)
      f.write('Condition & Model & Accuracy & Weighted F1 & Macro-F1 '+bs+bs+' '+bs+'midrule\n')
      for label,feature,scope in conditions:
        for model in model_order:
          a1,s1=agg[(label,model)]['accuracy']; f1,s2=agg[(label,model)]['f1_weighted']; fm,s3=agg[(label,model)]['f1_macro']
          descr={'A':'AQI in, global KNN','B':'AQI in, train-only KNN','C':'AQI out, global KNN','D':'AQI out, train-only KNN'}[label]
          f.write(f'{descr} & {model} & {a1:.2f} ${bs}pm$ {s1:.2f} & {f1:.2f} ${bs}pm$ {s2:.2f} & {fm:.2f} ${bs}pm$ {s3:.2f} '+bs+bs+'\n')
      f.write('\\bottomrule\\end{tabular}\\end{table*}\n')
    # Compact table for the paper's causal-factor contrasts (descriptive, n=3 seeds).
    with open(root/'paper_factor_effects_table.tex','w',encoding='utf-8') as f:
      f.write('\\begin{table*}[t]\\centering\\caption{Paired factor contrasts across matched seeds (percentage points; mean $\\pm$ sample SD).}\\label{tab:effects}\\small\\begin{tabular}{lllr}\\toprule\n')
      bs=chr(92)
      f.write('Model & Metric & Contrast & Mean $'+bs+'pm$ SD '+bs+bs+' '+bs+'midrule\n')
      for model in model_order:
       for metric in ('accuracy','f1_macro'):
        for factor,stratum in [('AQI inclusion','global_before_split'),('AQI inclusion','fit_on_train_only'),('Global minus train-only imputation','AQI included=False'),('Global minus train-only imputation','AQI included=True'),('Interaction: AQI-by-imputation','difference of differences')]:
         vals=grouped[(model,metric,factor,stratum)]; mu,sd=mean_sd(vals)
         name={'accuracy':'Accuracy','f1_macro':'Macro-F1'}[metric]
         contrast=(factor+' ('+stratum.replace('global_before_split','global KNN').replace('fit_on_train_only','train-only KNN')+')')
         f.write(f'{model} & {name} & {contrast} & {mu:.2f} ${bs}pm$ {sd:.2f} '+bs+bs+'\n')
      f.write('\\bottomrule\\end{tabular}\\end{table*}\n')
    # Compact coordinates for the paper's paired factorial plot.
    with open(root/'paper_plot_coordinates.csv','w',newline='',encoding='utf-8') as f:
      w=csv.writer(f); w.writerow(['model','aqi_included','imputation_scope','accuracy_mean','accuracy_sd','macro_f1_mean','macro_f1_sd'])
      for aq in (True,False):
       for scope in ('global_before_split','fit_on_train_only'):
        for model in model_order:
         vals=[r for r in rows if r['model']==model and r['aqi_included']==aq and r['imputation_scope']==scope]
         am,as_=mean_sd([r['accuracy'] for r in vals]); fm,fs=mean_sd([r['f1_macro'] for r in vals])
         w.writerow([model,aq,scope,f'{am:.3f}',f'{as_:.3f}',f'{fm:.3f}',f'{fs:.3f}'])
    # Native PGFPlots figure uses the same raw score means and SDs as the tables.
    with open(root/'paper_accuracy_plot.tex','w',encoding='utf-8') as f:
      f.write('\\begin{tikzpicture}\\begin{axis}[width=0.88\\textwidth,height=5.4cm,ybar,bar width=8pt,symbolic x coords={A,B,C,D},xtick=data,ylabel={Accuracy (\\%)},xlabel={Condition},ymin=0,legend style={at={(0.5,-0.28)},anchor=north,legend columns=2},error bars/y dir=both,error bars/y explicit]\n')
      for model in model_order:
        coords=[]
        for label,feature,scope in conditions:
          mu,sd=agg[(label,model)]['accuracy']; coords.append(f'({label},{mu:.3f}) +- (0,{sd:.3f})')
        f.write('\\addplot+[error bars/.cd,y dir=both,y explicit] coordinates {'+' '.join(coords)+'};\\addlegendentry{'+model+'}\n')
      f.write('\\end{axis}\\end{tikzpicture}\n')
    print('Generated paired factor effects, summary, paper table and coordinates in',root)
if __name__=='__main__':main()
