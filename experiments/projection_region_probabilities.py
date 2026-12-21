"""Independent experiment at m/r=kappa. Exact scale integration with noncentral chi-square CDFs."""
import numpy as np
from scipy.special import ndtr,ndtri,softmax
from scipy.stats import ncx2,chi2
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import brentq
import argparse
import csv
from pathlib import Path
lam=.25;kappa=.25;level=.90;z=ndtri(level)
h=lam/(1+lam);q=1-h;tau=q*q/(kappa+h*h);a=h*h*q*q/(kappa+h*h)
v0=2*h*h;v1=v0*(1+tau);B=q*q*kappa/(kappa+h*h)
sigma=np.sqrt(2*(h*h-a)**2+4*lam*(h*q+a)**2)
b=z*(np.sqrt(v0)+np.sqrt(v1))/(2*B)
print('h,tau,v0,v1,B,sigma,b',h,tau,v0,v1,B,sigma,b,flush=True)
print('coverage limits',ndtr((-b*B+z*np.sqrt(v0))/sigma),ndtr((-b*B+z*np.sqrt(v1))/sigma),'posterior content',ndtr(z/np.sqrt(1+tau)),flush=True)
def run(r, reps=4096, refine=False):
 m=round(kappa*r);rng=np.random.default_rng(86432+r)
 amp=np.sqrt(r*lam+b*np.sqrt(r));yy=rng.standard_normal(4096)[:reps]+amp;orth=rng.chisquare(r-1,size=reps);T=yy**2+orth
 t=np.zeros(reps)
 for it in range(50):
  s=np.exp(t);hs=s*lam/(1+s*lam);rr=1-hs
  score=.5*(m*(s-1)+r*hs-T*hs*rr)
  info=.5*(m*s+r*hs*rr-T*hs*rr*(1-2*hs))
  step=np.clip(score/info,-.25,.25);t-=step
  if abs(step).max()<1e-12:break
 assert it<49
 s=np.exp(t);hf=s*lam/(1+s*lam);rr=1-hf
 info=.5*(m*s+r*hf*rr-T*hf*rr*(1-2*hf))
 assert info.min()>0
 # moving grid centered at each fitted log-scale, with generous tail range
 nq=180 if refine else 120;width=16 if refine else 12
 nodes,wt=leggauss(nq);ts=t[:,None]+width*nodes[None,:]/np.sqrt(info[:,None]);ss=np.exp(ts)
 hs=ss*lam/(1+ss*lam)
 logwt=.5*m*(ts-ss)-.5*r*np.log1p(ss*lam)-.5*T[:,None]/(1+ss*lam)+np.log(wt)
 prob=softmax(logwt,axis=1)
 hb=(prob*hs).sum(axis=1);vh=(prob*(hs-hb[:,None])**2).sum(axis=1)

 from scipy.special import ndtr
 gn,gw=hermgauss(64);gn2=2*gn*gn;gw=gw/np.sqrt(np.pi)
 rows = []
 for k in [1,16,256,1024,r]:
  Tk=yy**2 if k==1 else T if k==r else yy**2+orth*rng.beta((k-1)/2,(r-k)/2,size=reps)
  radii=[]
  for i in range(reps):
   if k==1:rad=(hb[i]+vh[i]*Tk[i])*chi2.ppf(level,1)
   else:
    fun=lambda v:chi2.cdf((v-(hb[i]+vh[i]*Tk[i])*gn2)/hb[i],k-1)@gw-level
    rad=brentq(fun,.01*k*hb[i],3*k*hb[i]+50)
   radii.append(rad)
  radii=np.array(radii);nc=(hs-hb[:,None])**2*Tk[:,None]/hs
  content=(prob*ncx2.cdf(radii[:,None]/hs,k,nc)).sum(axis=1)
  rows.append((r, k, float(content.mean()), float(ndtr(z/np.sqrt(1+tau*k/r)))))
 return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute posterior probabilities for projection regions.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "projection_regions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["rank", "projected_rank", "posterior_probability", "normal_limit"])
        writer.writerows(run(4096, 512))
