import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
from .classical import frequency

def pair_events(a,b,tolerance):
    if not len(a) or not len(b):
        return []
    cost=abs(a[:,None]-b[None,:]).astype(float)
    # The penalty makes cardinality primary and timing distance secondary.
    allowed=cost<=tolerance
    cost[~allowed]=100000.
    row,col=linear_sum_assignment(cost)
    return [(a[i],b[j]) for i,j in zip(row,col) if allowed[i,j]]

def errors(truth,pred,history,origins,settings,bounds):
    rows=[]
    phase=[]
    t=np.arange(80)/80
    for i,(y,p,hist) in enumerate(zip(truth,pred,history)):
        freq=frequency(hist,bounds)
        design=np.column_stack([np.ones(80),np.cos(2*np.pi*freq*t),np.sin(2*np.pi*freq*t)])
        for c,target in enumerate(["pitch","heave"]):
            unit=["degree","mm"][c]
            fit=np.linalg.lstsq(design,np.stack([y[:,c],p[:,c]],axis=1),rcond=None)[0]
            amp=np.hypot(fit[1],fit[2])
            angles=np.arctan2(fit[2],fit[1])
            lag=np.angle(np.exp(1j*(angles[1]-angles[0])))/(2*np.pi*freq) if amp.min()>1e-10 else np.nan
            phase.append(dict(origin=origins[i],target=target,unit=unit,history_f_hz=freq,
                              amplitude_abs=abs(amp[1]-amp[0]),phase_lag_s=lag,phase_abs_s=abs(lag)))
            for event,sign in [("peak",1),("trough",-1)]:
                rule=dict(prominence=max(1e-10,hist[:,c].std()*settings["prominence_history_sd"]),
                          distance=settings["min_distance_samples"])
                a=find_peaks(sign*y[:,c],**rule)[0]
                b=find_peaks(sign*p[:,c],**rule)[0]
                pairs=pair_events(a,b,settings["match_tolerance_samples"])
                base=dict(origin=origins[i],target=target,unit=unit,event=event)
                for ai,bi in pairs:
                    rows.append(dict(**base,status="matched",actual_lead=ai+1,predicted_lead=bi+1,
                        amplitude_signed=p[bi,c]-y[ai,c],amplitude_abs=abs(p[bi,c]-y[ai,c]),
                        timing_signed_s=(bi-ai)/80,timing_abs_s=abs(bi-ai)/80))
                for ai in set(a)-{u for u,_ in pairs}:
                    rows.append(dict(**base,status="missed",actual_lead=ai+1))
                for bi in set(b)-{v for _,v in pairs}:
                    rows.append(dict(**base,status="false",predicted_lead=bi+1))
    cols=["origin","target","unit","event","status","actual_lead","predicted_lead","amplitude_signed","amplitude_abs","timing_signed_s","timing_abs_s"]
    return pd.DataFrame(rows,columns=cols),pd.DataFrame(phase)

