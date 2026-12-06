#!/usr/bin/env python3
import json
from pathlib import Path
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
d=json.loads((root/'manifests/diffusion_math_preflight.json').read_text())
r=d['steps'];t=[x['t'] for x in r]
fig,ax=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
ax[0,0].plot(t,[x['alpha_bar'] for x in r],color='#225ea8',lw=2)
ax[0,0].set(title='DDPM cumulative signal power',xlabel='Diffusion timestep',ylabel='alpha_bar',ylim=(0,1.02))
ax[0,1].plot(t,[x['snr'] for x in r],label='SNR = alpha_bar / (1-alpha_bar)',lw=2)
ax[0,1].plot(t,[x['inverse_snr'] for x in r],label='Inverse SNR',lw=2)
ax[0,1].set_yscale('log');ax[0,1].set(title='Equivalent native-loss timestep weights',xlabel='Diffusion timestep',ylabel='Weight (log scale)');ax[0,1].legend(fontsize=8)
ax[1,0].plot(t,[x['eps_to_x0_jacobian'] for x in r],color='#d95f0e',lw=2)
ax[1,0].set_yscale('log');ax[1,0].set(title='Clean-estimate Jacobian for epsilon prediction',xlabel='Diffusion timestep',ylabel='sqrt((1-alpha_bar)/alpha_bar)')
ax[1,1].plot(t,[x['snr_x0_mse'] for x in r],label='SNR × clean-latent MSE',lw=2)
ax[1,1].plot(t,[x['epsilon_mse'] for x in r],'--',label='Equivalent epsilon MSE',lw=1.5)
ax[1,1].set(title='Numerical identity check (fixed error)',xlabel='Diffusion timestep',ylabel='MSE');ax[1,1].legend(fontsize=8)
fig.suptitle('Official MARDM 50-step cosine schedule',fontsize=14)
out=root/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'ddpm_cosine_schedule.png',dpi=180)
print(out/'ddpm_cosine_schedule.png')
