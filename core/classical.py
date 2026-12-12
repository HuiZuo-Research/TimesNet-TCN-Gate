import numpy as np
from scipy.optimize import minimize_scalar

def _wave(t,f):
    return np.column_stack([np.ones(len(t)),np.cos(2*np.pi*f*t),np.sin(2*np.pi*f*t)])

def frequency(x,bounds):
    # Each motion contributes equally; no wave measurements or observations after origin.
    z=x-x.mean(0)
    z=z/np.maximum(z.std(0),1e-8)
    n=len(z)
    freq=np.fft.rfftfreq(1024,1/80)
    allowed=np.flatnonzero((freq>=bounds[0])&(freq<=bounds[1]))
    fft=np.fft.rfft(z,n=1024,axis=0)
    peak=freq[allowed[np.argmax((abs(fft[allowed])**2).sum(1))]]
    t=np.arange(n)/80
    def residual(f):
        d=_wave(t,f)
        return np.square(z-d@np.linalg.lstsq(d,z,rcond=None)[0]).sum()
    return minimize_scalar(residual,bounds=(max(bounds[0],peak-.25),min(bounds[1],peak+.25)),
                           method="bounded").x

def forecast(name,x,cfg):
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(160,2):
        raise ValueError("Historical forecaster requires a single 160 x 2 window")
    if name=="direct_ar":
        p=cfg["classical"][name]["order"]
        ridge=cfg["classical"][name]["ridge"]
        # Fit each channel's 80 direct AR horizons from historical pairs only.
        result=np.empty((80,2))
        for c in range(2):
            mu=x[:,c].mean()
            series=x[:,c]-mu
            lags=np.lib.stride_tricks.sliding_window_view(series,p)
            for h in range(1,81):
                design=lags[:-h]
                labels=series[p+h-1:]
                coef=np.linalg.solve(design.T@design+ridge*np.eye(p),design.T@labels)
                result[h-1,c]=mu+lags[-1]@coef
        return result
    f=frequency(x,cfg["frequency_search_hz"])
    if name=="period_repeat":
        lag=int(np.clip(round(80/f),1,160))
        return x[160-lag+np.arange(80)%lag]
    if name=="harmonic":
        d=_wave(np.arange(160)/80,f)
        return _wave(np.arange(160,240)/80,f)@np.linalg.lstsq(d,x,rcond=None)[0]
    raise ValueError(name)

