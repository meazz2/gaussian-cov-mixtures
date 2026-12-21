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
 err=hb*hb*T-2*hb*amp*yy+amp*amp
 errfit=hf*hf*T-2*hf*amp*yy+amp*amp
 ncp=(hs-hb[:,None])**2*T[:,None]/hs
 fmix=(prob*ncx2.cdf(err[:,None]/hs,r,ncp)).sum(axis=1)
 ff=chi2.cdf(errfit/hf,r)
 # exact radial law of moment-matched Gaussian, hb*chi2(r-1)+(hb+vh*T)*chi2(1)
 gn,gw=hermgauss(80 if refine else 48);gn2=2*gn*gn;gw=gw/np.sqrt(np.pi)
 fg=chi2.cdf((err[:,None]-(hb+vh*T)[:,None]*gn2)/hb[:,None],r-1)@gw
 # radius of moment Gaussian and its posterior content under the mixture
 radii=[]
 for i in range(reps):
  fun=lambda v:chi2.cdf((v-(hb[i]+vh[i]*T[i])*gn2)/hb[i],r-1)@gw-level
  rad=brentq(fun,.1*r*hb[i],3*r*hb[i]+30)
  radii.append(rad)
 radii=np.array(radii)
 content=(prob*ncx2.cdf(radii[:,None]/hs,r,ncp)).sum(axis=1)
 # fitted Gaussian with derived radial variance correction, exact baseline chi-square quantile
 vgauss=2*r*hf**2;grad=r*hf*(1-hf);extra=grad*grad/info
 corrected=hf*chi2.ppf(level,r)+z*(np.sqrt(vgauss+extra)-np.sqrt(vgauss))
 bc=(errfit<=corrected).astype(int);bp=(fmix<=level).astype(int);bg=(fg<=level).astype(int);bf=(ff<=level).astype(int)
 vals=[r,m,reps,bg.mean(),bf.mean(),bp.mean(),bc.mean(),abs(bp-bg).mean(),np.std(bp-bg,ddof=1)/np.sqrt(reps),abs(bp-bc).mean(),content.mean(),content.std(ddof=1)/np.sqrt(reps)]
 print(vals,'max boundary mass',prob[:,[0,-1]].max(),flush=True)
 arr=np.stack([fmix,fg,ff,errfit-corrected,content],axis=1)
 if refine:
  old=np.load('flat_'+str(r)+'.npy')[:reps];print('refinement',np.max(abs(old-arr),axis=0),flush=True)
 else:np.save('flat_'+str(r)+'.npy',arr)
 return vals
if __name__=='__main__':
 out=[]
 for r in [256,1024,4096,16384]:
  out.append(run(r));run(r,256,True)
 with open('flat.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['rank','m','responses','moment_G','fitted_G','mixture','corrected','discord_moment','paired_se','discord_corrected','posterior_content','content_se']);w.writerows(out)
