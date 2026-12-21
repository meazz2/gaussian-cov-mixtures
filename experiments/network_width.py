"""Exact conditional quadrature for one-branch Gaussian-readout networks."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import roots_hermite, roots_legendre, softmax
from scipy.stats import chi2, ncx2, norm

RESULTS = Path(__file__).resolve().parent / "results"
WIDTHS = (256, 1024, 4096, 16384)
TV_SIZES = (256, 1024, 4096)
COV_SIZES = (1024, 4096)
TV_METHODS = ("prior", "plug", "mm", "lap")
COV_METHODS = ("prior", "plug", "mm", "lap", "corr", "full")
LEVEL = .9


@lru_cache(maxsize=None)
def integration_nodes(order):
    x, w = roots_legendre(order)
    h, hw = roots_hermite(order)
    return x, w, np.sqrt(2) * h, hw / np.sqrt(np.pi)


def scale_fit(n, m, lam, energy):
    # In scale coordinates, V'(s) has numerator
    # m(s-1)(1+lam*s)^2 + n*lam*s*(1+lam*s) - lam*energy*s.
    # Coefficients other than the linear term have signs +,+,-, so
    # Descartes' rule gives exactly one positive root in either case.
    assert 0 < lam <= 2
    lo = np.zeros_like(energy)
    hi = 2. + lam * energy / m
    den = 1 + lam * hi
    while np.any(m * (1 - 1 / hi) + lam * (n / den - energy / den**2) <= 0):
        hi *= 2
        den = 1 + lam * hi
    for _ in range(49):
        s = (lo + hi) / 2
        v = 1 + lam * s
        derivative = m * (1 - 1 / s) + lam * (n / v - energy / v**2)
        lower = derivative < 0
        lo = np.where(lower, s, lo)
        hi = np.where(lower, hi, s)
    s = (lo + hi) / 2
    v = 1 + lam * s
    info = (m / s**2 - n * lam**2 / v**2 + 2 * lam**2 * energy / v**3) / 2
    assert np.all(info > 0)
    return s, info


def mean_and_variance(h, w):
    mean = np.sum(h * w, axis=-1)
    return mean, np.sum((h - mean[:, None])**2 * w, axis=-1)


def posterior_components(n, m, lam, energy, order, window):
    x, w, z, zw = integration_nodes(order)
    mode, info = scale_fit(n, m, lam, energy)
    log_sd = 1 / (mode * np.sqrt(info))
    t = np.log(mode)[:, None] + window * log_sd[:, None] * x
    s = np.exp(t)
    v = 1 + lam * s
    log_kernel = (m * (t - s) - n * np.log(v) - energy[:, None] / v) / 2
    w_exact = softmax(log_kernel + np.log(w), axis=-1)
    h_exact = lam * s / v

    sl = mode[:, None] * np.exp(log_sd[:, None] * z)
    h_lap = lam * sl / (1 + lam * sl)
    w_lap = np.broadcast_to(zw, h_lap.shape)
    return h_exact, w_exact, h_lap, w_lap, mode, info


def tv_for_observation(n, m, lam, energy, outer, inner, window):
    h, weights, lap, lw, mode, _ = posterior_components(
        n, m, lam, np.array([energy]), inner, window
    )
    h, weights, lap, lw = h[0], weights[0], lap[0], lw[0]
    hf = lam * mode[0] / (1 + lam * mode[0])
    h0 = lam / (1 + lam)
    hbar = np.dot(weights, h)
    hvar = np.dot(weights, (h - hbar)**2)
    magnitude = np.sqrt(energy / hf)

    nodes, w = integration_nodes(outer)[:2]
    a = 10.
    b = max(24., 11 * np.sqrt(1 + n/m))
    if window > 14:
        a *= 1.2
        b *= 1.18
    df = n - 1
    radial_sd = np.sqrt(2*df)
    radial_lo = max(-b, -df / radial_sd)
    radial_mid = (b + radial_lo) / 2
    radial_half = (b - radial_lo) / 2
    standardized = radial_mid + radial_half * nodes
    radial = df + radial_sd * standardized
    parallel = a * nodes
    integration_weights = a * radial_half * np.outer(w, w)

    def density(mean, var, perp, mixture_weights):
        x_pdf = norm.pdf(parallel[None,:], np.asarray(mean)[:,None], np.sqrt(np.asarray(var)[:,None]))
        scale = np.asarray(perp)[:,None]
        y_pdf = radial_sd * chi2.pdf(radial[None,:] / scale, df) / scale
        return (x_pdf.T * mixture_weights) @ y_pdf

    def gaussian(mean, var, perp):
        return density([mean], [var], [perp], [1.])

    def conditional(hs, prob):
        return density((hs-hf)*magnitude, hs/hf, hs/hf, prob)

    target = conditional(h, weights)
    candidates = {
        "prior": gaussian((h0-hf)*magnitude, h0/hf, h0/hf),
        "plug": gaussian(0.,1.,1.),
        "mm": gaussian((hbar-hf)*magnitude, (hbar+energy*hvar)/hf, hbar/hf),
        "lap": conditional(lap, lw),
    }
    tv = {k: .5*np.sum(integration_weights*np.abs(v-target)) for k,v in candidates.items()}
    mass = max(abs(np.sum(integration_weights * g) - 1)
               for g in [target,*candidates.values()])
    return tv, mass


def run_tv(reps):
    rows, checks = [], []
    for n in TV_SIZES:
        lam = n**(-.5)
        energies = np.random.default_rng(200618+n).chisquare(n, reps)
        for m in WIDTHS:
            measurements = []
            for j, energy in enumerate(energies):
                values, mass = tv_for_observation(n, m, lam, energy, 352, 144, 14)
                measurements.append(values)
                if j in [0, 1, np.argmax(energies), np.argmin(energies)]:
                    finer, refined_mass = tv_for_observation(n, m, lam, energy, 616, 196, 17)
                    checks.append(dict(n=n,m=m,draw=j,mass=mass,
                         refined_mass=refined_mass, **{k:abs(finer[k]-v) for k,v in values.items()}))
            for method in TV_METHODS:
                v = np.array([r[method] for r in measurements])
                rows.append(dict(n=n,m=m,method=method,mean=v.mean(),se=v.std(ddof=1)/np.sqrt(reps)))
            print("tv",n,m,{k:round(np.mean([r[k] for r in measurements]),5) for k in TV_METHODS},flush=True)
    return rows, checks


def exact_cdf(n, lam, energy, center, threshold, h, posterior_weights):
    nc = (h-center[:,None])**2*energy[:,None]/h
    return np.sum(posterior_weights * ncx2.cdf(threshold[:,None]/h, n, nc),axis=1)


def inverse_cdf(cdf, upper):
    lo = np.zeros_like(upper)
    hi = upper.copy()
    assert np.all(cdf(hi) > LEVEL)
    for _ in range(43):
        mid = (lo+hi)/2
        below = cdf(mid) < LEVEL
        lo = np.where(below,mid,lo)
        hi = np.where(below,hi,mid)
    return (lo+hi)/2


def coverage_for_batch(n, m, lam, f_norm, parallel_noise, perp, order, window):
    y = f_norm + parallel_noise
    energy = y*y+perp
    h, weights, lap, lw, mode, info = posterior_components(n,m,lam,energy,order,window)
    hbar, hvar = mean_and_variance(h,weights)
    h_lap, _ = mean_and_variance(lap,lw)
    hf = lam*mode/(1+lam*mode)
    h0 = np.full(len(y), lam/(1+lam))
    v = 2*n*hf**2
    g = n*lam/(1+lam*mode)**2
    e = g*g/info
    chiquant = chi2.ppf(LEVEL,n)
    q0,qf = h0*chiquant,hf*chiquant
    qc = qf + norm.ppf(LEVEL)*(np.sqrt(v+e)-np.sqrt(v))
    axis_var = hbar + energy*hvar

    def mm_cdf(x):
        z, zw = integration_nodes(order)[2:]
        return chi2.cdf((x[:,None] - axis_var[:,None]*z**2)/hbar[:,None],n-1) @ zw

    qmm = inverse_cdf(mm_cdf,
        (n-1)*hbar+axis_var+14*np.sqrt(2*((n-1)*hbar*hbar+axis_var*axis_var)))
    qlap = inverse_cdf(lambda t:exact_cdf(n,lam,energy,h_lap,t,lap,lw),
        (n+14*np.sqrt(2*n))*h_lap+0.5*n)
    centers = dict(prior=h0,plug=hf,mm=hbar,lap=h_lap,corr=hf,full=hbar)
    q = dict(prior=q0,plug=qf,mm=qmm,lap=qlap,corr=qc)
    loss = {k:(center*y-f_norm)**2+center**2*perp for k,center in centers.items()}
    prob = {k:exact_cdf(n,lam,energy,center,q[k],h,weights) if k in q
            else np.full(len(y),LEVEL) for k,center in centers.items()}
    indicators = {k:loss[k]<=q[k] if k in q else
        exact_cdf(n,lam,energy,hbar,loss[k],h,weights)<=LEVEL for k in centers}
    return np.array([prob[k] for k in COV_METHODS]).T, np.array([indicators[k] for k in COV_METHODS]).T


def run_coverage(reps):
    rows,checks=[],[]
    for n in COV_SIZES:
        lam,b = .25,.9167583082
        f_norm = np.sqrt(n*lam+b*np.sqrt(n))
        rng = np.random.default_rng(200918+n)
        z = rng.standard_normal(reps)
        w = rng.chisquare(n-1,reps)
        for m in WIDTHS:
            batches = [coverage_for_batch(n,m,lam,f_norm,z[i:i+128],w[i:i+128],72,12)
                       for i in range(0,reps,128)]
            probs, indicators = (np.concatenate(v,axis=0) for v in zip(*batches))
            indices = np.unique(np.r_[np.arange(12), np.argmax(z),np.argmin(z)])
            fine_prob, fine_ind = coverage_for_batch(n,m,lam,f_norm,z[indices],w[indices],128,16)
            checks.append(dict(n=n,m=m,probability_change=np.max(abs(fine_prob-probs[indices])),
                               indicator_changes=np.count_nonzero(fine_ind!=indicators[indices])))
            for j,k in enumerate(COV_METHODS):
                disagree = indicators[:,j] != indicators[:,-1]
                rows.append(dict(n=n,m=m,method=k,content=np.mean(probs[:,j]),
                                 coverage=np.mean(indicators[:,j]),disagree=np.mean(disagree),
                                 coverage_se=indicators[:,j].std(ddof=1)/np.sqrt(reps),
                                 disagreement_se=disagree.std(ddof=1)/np.sqrt(reps)))
            print("coverage",n,m,np.round(probs.mean(axis=0),4),np.round(indicators.mean(axis=0),4),flush=True)
    return rows,checks


def write(rows, name):
    with (RESULTS/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    RESULTS = args.output
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows,checks=run_tv(32)
    write(rows,"width_tv.csv")
    write(checks,"width_tv_checks.csv")
    rows,checks=run_coverage(512)
    write(rows,"width_coverage.csv")
    write(checks,"width_coverage_checks.csv")
