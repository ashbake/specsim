# calc signal to noise
#%matplotlib
#
import sys,matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pylab as plt

font = {'size'   : 14}
matplotlib.rc('font', **font)

from pathlib import Path
try:
	ROOT = Path(__file__).resolve().parent.parent
except NameError: # running interactively; assume cwd is examples/
	ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT))

from specsim.config import simulate_from_config
import os

plt.ion()

if __name__=='__main__':
	#load inputs
	configfile = str(ROOT / 'configs' / 'hispec_snr.cfg')
	sim = simulate_from_config(configfile)

	observation = sim.observe()
	sim.plot_snr_orders(snrtype='res_element', mode='peak', savepath='./output/')
	#plt.axhline(30,c='k',ls='--')
	#sim.plot_snr(snrtype='res_element', savepath='./output/')
	#plt.axhline(30,c='k',ls='--')
	rv = sim.rv_precision(telluric_cutoff=0.2, velocity_cutoff=2)
	sim.plot_rv_err(rv, savepath='./output/')
	sim.plot_coupling()
	#sim.plot_doppler_spectrographs()
	#sim.plot_snr()
	sim.plot_spec_background()
	#sim.plot_telluric_mask()
	#sim.plot_throughput()
	#sim.plot_track_background()
	#sim.plot_tracking_bands()
