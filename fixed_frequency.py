"""Retrospective harmonic diagnostic with a record-level wave frequency."""
import numpy as np
import pandas as pd
from core.config import ROOT
from core.protocol import configuration, checked_data

def main():
    data,_=checked_data(configuration())
    ref=pd.read_csv(ROOT/"reports/Wave_record_diagnostics.csv").set_index("condition")
    fe=ref.at[4,"f_wave_fit_Hz"]
    y=data[4].values
    t=np.arange(240)/80
    X=np.column_stack([np.ones(len(t)),np.cos(2*np.pi*fe*t),np.sin(2*np.pi*fe*t)])
    origins=np.arange(1360,1521)[:,None]
    histories=y[origins+np.arange(-160,0)]
    tests=y[origins+np.arange(80)]
    predictions=X[160:] @ np.linalg.pinv(X[:160]) @ histories
    nrmse=np.sqrt(np.mean((predictions-tests)**2,axis=(0,1)))/y[1360:].std(axis=0)
    print("Retrospective diagnostic only. Frequency from the full C4 wave record.")
    print("Frequency, pitch and heave NRMSE, Macro-NRMSE",fe,nrmse,nrmse.mean())
if __name__=="__main__":
    main()

