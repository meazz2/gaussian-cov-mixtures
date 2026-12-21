from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import ndtr

root = Path.cwd()
src = root / "generated"

def read(name):
    with (root/"results"/name).open() as f:
        return list(csv.DictReader(f))

def delta(rho):
    x = np.sqrt((1+rho)*np.log1p(rho)/rho)
    return 2*(ndtr(x)-ndtr(x/np.sqrt(1+rho)))

def generate_figure(rows):
    plt.rcParams.update({"font.size": 9, "axes.spines.top":False, "axes.spines.right":False,
                         "pdf.fonttype":42})
    fig, axes = plt.subplots(1,2,figsize=(7.05,2.90),layout="constrained")
    palette = {256:"#00628a",1024:"#9e482b",4096:"#387546"}
    markers = {256:'o',1024:'s',4096:'^'}
    n_values = sorted({int(r["n"]) for r in rows})
    for n in n_values:
        for ax,method in zip(axes,("mm","lap")):
            group = sorted([r for r in rows if int(r["n"])==n and r["method"]==method],key=lambda r:int(r["m"]),reverse=True)
            rho = np.array([n/(1+n**(-.5))**2/int(r["m"]) for r in group])
            ax.errorbar(rho,[float(r["mean"]) for r in group],
                        yerr=[1.96*float(r["se"]) for r in group],capsize=2,
                        color=palette[n],marker=markers[n],lw=.9,ms=5, label=f"$n={n:,}$")
    rho = np.geomspace(.013,17,250)
    axes[0].plot(rho,delta(rho),color='#222222',lw=1.,ls='--',label=r'$\Delta(\rho)$')
    for ax,title in zip(axes,("Posterior moment matching","Log-scale Laplace mixture")):
        ax.set(xscale='log',xlabel=r'Spectral ratio $r_{\rm res}/m$',title=title)
        ax.grid(axis='y',lw=.5,alpha=.27)
        ax.legend(fontsize=7.4,loc='upper left',frameon=False)
    axes[0].set_ylabel('Mean total variation')
    axes[1].set_yscale('log')
    fig.savefig(src/'figures/width_transition.pdf')
    plt.close(fig)

def groups(rows, fields, methods):
    for n,m in sorted({(int(r["n"]),int(r["m"])) for r in rows}):
        cell={r["method"]:r for r in rows if int(r["n"])==n and int(r["m"])==m}
        yield n,m,[[float(cell[j][f]) for j in methods] for f in fields]

def dump(name, headings, rows):
    body=[r'\begin{tabular}{@{}'+'r'*len(headings)+r'@{}}',r'\toprule',' & '.join(headings)+r' \\',r'\midrule']
    body+=[' & '.join(row)+r' \\' for row in rows]
    body+=[r'\bottomrule',r'\end{tabular}']
    (src/name).write_text('\n'.join(body)+'\n')

def tabulate_tv(rows):
    methods=['prior','plug','mm','lap']
    output=[]
    for n,m,(means,errors) in groups(rows,['mean','se'],methods):
        output.append([f"{n:,}",f"{m:,}"]+[f"{a:.4f} ({b:.4f})" for a,b in zip(means,errors)])
    dump('width_tv_table.tex',["$n$","$m$","Prior match","Plug-in","Posterior match","Log-Laplace"],output)

def tabulate_coverage(rows):
    methods=['prior','plug','mm','lap','corr','full']
    heads=["$n$","$m$","Prior match","Plug-in","Posterior match","Log-Laplace","Adjusted","Exact"]
    for metric,file in [('coverage','width_cov_table.tex'),('content','width_prob_table.tex'),
                        ('disagree','width_disagree_table.tex')]:
        output=[]
        for n,m,(values,) in groups(rows,[metric],methods):
            output.append([f"{n:,}",f"{m:,}"]+[f"{v:.3f}" for v in values])
        dump(file,heads,output)

if __name__=='__main__':
    (src/'figures').mkdir(parents=True,exist_ok=True)
    tv=read('width_tv.csv')
    generate_figure(tv)
    tabulate_tv(tv)
    tabulate_coverage(read('width_coverage.csv'))
