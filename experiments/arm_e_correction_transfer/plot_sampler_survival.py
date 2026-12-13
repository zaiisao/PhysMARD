#!/usr/bin/env python3
"""Plot immediate and terminal paired sampler correction survival."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('experiments/arm_e_correction_transfer/results/sampler_survival/sampler_survival.csv'));p.add_argument('--output',type=Path,default=Path('experiments/arm_e_correction_transfer/results/sampler_survival/survival.png'));a=p.parse_args();d=pd.read_csv(a.input);labels=['Early (2)','Middle (8)','Late (15)'];x=range(len(d));fig,ax=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
 ax[0].plot(x,d.before_fixed_speed_m_s,'o--',label='Before injection');ax[0].plot(x,d.after_AE_projection_speed_m_s,'o-',label='Immediately after AE projection');ax[0].plot(x,d.terminal_fixed_path_speed_baseline_m_s,'s--',label='Terminal baseline');ax[0].plot(x,d.terminal_fixed_path_speed_guided_m_s,'s-',label='Terminal corrected');ax[0].set_xticks(list(x),labels);ax[0].set_ylabel('Fixed-path support speed (m/s)');ax[0].legend(fontsize=8);ax[0].grid(alpha=.25)
 ax[1].plot(x,d.terminal_fixed_path_nll_baseline_nats,'s--',label='Terminal baseline');ax[1].plot(x,d.terminal_fixed_path_nll_guided_nats,'s-',label='Terminal corrected');ax[1].set_xticks(list(x),labels);ax[1].set_ylabel('Fixed-path B6 NLL (nats; lower is better)');ax[1].legend(fontsize=8);ax[1].grid(alpha=.25)
 fig.suptitle('Single-motion sampler survival (one seed; Arm-E-style proxy)');a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=170)
if __name__=='__main__':main()
