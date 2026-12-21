"""Independent experiment at m/r=kappa. Exact scale integration with noncentral chi-square CDFs."""
import numpy as np
from scipy.special import ndtr,ndtri,softmax
from scipy.stats import ncx2,chi2
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import brentq
import csv,time
lam=.25;kappa=.25;level=.90;z=ndtri(level)
h=lam/(1+lam);q=1-h;tau=q*q/(kappa+h*h);a=h*h*q*q/(kappa+h*h)
v0=2*h*h;v1=v0*(1+tau);B=q*q*kappa/(kappa+h*h)
sigma=np.sqrt(2*(h*h-a)**2+4*lam*(h*q+a)**2)
b=z*(np.sqrt(v0)+np.sqrt(v1))/(2*B)
print('h,tau,v0,v1,B,sigma,b',h,tau,v0,v1,B,sigma,b,flush=True)
print('coverage limits',ndtr((-b*B+z*np.sqrt(v0))/sigma),ndtr((-b*B+z*np.sqrt(v1))/sigma),'posterior content',ndtr(z/np.sqrt(1+tau)),flush=True)
def run(r,reps=4096,refine=False):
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
 zs=np.linspace(-4,4,161);errs=[]
 for co in np.linspace(0,1,5):
  sig=np.sqrt(hb+vh*T*co*co)
  dif=co*np.sqrt(T)[:,None]*(hs-hb[:,None])
  mx=np.zeros(reps)
  for zz in zs:
   F=(prob*ndtr((zz*sig[:,None]-dif)/np.sqrt(hs))).sum(axis=1)
   mx=np.maximum(mx,abs(F-ndtr(zz)))
  errs.append(mx)
 err=np.max(errs,axis=0)
 print('r,median,max projection CDF error on tested directions',r,np.median(err),np.max(err),flush=True)
if __name__ == "__main__":
    for r in [256,1024,4096,16384]:run(r,256)
