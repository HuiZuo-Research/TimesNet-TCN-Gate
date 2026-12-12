"""Post-hoc diagnostics only. No training module imports or reads this report."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from core.config import ROOT
from core.protocol import configuration,checked_data,Job,make_bundle
from core.config import data_file_path

def main():
    (ROOT/"reports").mkdir(exist_ok=True)
    cfg=configuration()
    data,_=checked_data(cfg)
    cross=make_bundle(cfg,data,Job("B","cross","tcn",42))
    source=np.concatenate([data[i].values[:1200] for i in (1,2,3)])
    rows=np.unique(cross.evaluation.origins[:,None]+np.arange(-160,0))
    target=data[4].values[rows]
    records=[]
    for i,unit in enumerate(cfg["revision"]["units"]):
        lo,hi=source[:,i].min(),source[:,i].max()
        mask=(target[:,i]<lo)|(target[:,i]>hi)
        records.append(dict(channel=["pitch","heave"][i],unit=unit,source_min=lo,source_max=hi,
                            unique_target_histories_n=len(rows),first_input_index=rows.min(),last_input_index=rows.max(),
                            c4_outside_count=mask.sum(),c4_outside_fraction=mask.mean(),
                            source_mean=cross.scaler.mean[i],source_sd=cross.scaler.std[i],
                            c4_z_min=((target[:,i]-cross.scaler.mean[i])/cross.scaler.std[i]).min(),
                            c4_z_max=((target[:,i]-cross.scaler.mean[i])/cross.scaler.std[i]).max()))
    pd.DataFrame(records).to_csv(ROOT/"reports/Cross_input_shift.csv",index=False)
    frame=pd.read_excel(data_file_path(cfg),sheet_name=cfg["sheet_name"])
    out=[]
    for i,c in data.items():
        y=frame.wave.iloc[(i-1)*1600:i*1600].to_numpy()
        t=c.time_s
        def fit(freq):
            d=np.column_stack([np.ones(len(t)),np.cos(2*np.pi*freq*t),np.sin(2*np.pi*freq*t)])
            coeff=np.linalg.lstsq(d,y,rcond=None)[0]
            return np.square(y-d@coeff).sum(),np.hypot(*coeff[1:])
        bins=np.fft.rfftfreq(len(t),1/80)
        peak=bins[np.argmax(abs(np.fft.rfft(y-y.mean())))]
        freq=minimize_scalar(lambda f:fit(f)[0],bounds=(peak-.05,peak+.05),method="bounded").x
        out.append(dict(condition=i,f_wave_fit_Hz=freq,fundamental_amplitude_mm=fit(freq)[1],
                        record_period_s=1/freq,source="record harmonic fit; post-hoc only"))
    pd.DataFrame(out).to_csv(ROOT/"reports/Wave_record_diagnostics.csv",index=False)
    print(pd.DataFrame(records).to_string(index=False))
if __name__=="__main__":
    main()

