##############################################################
# Plots of a simulated scene
###############################################################
#
# Two ways in, same figures:
#
#     sim.plot_snr(snrtype='res_element')                  # the usual one
#     plot.plot_snr(spectrograph, ao_system, filt, star)   # objects by hand
#
# The methods come from SimulatePlotsMixin at the bottom of this file, which
# Simulate inherits. They exist because every plot here needs three or four
# domain objects that a Simulate already holds, and naming them at each call
# site reads badly:
#
#     plot.plot_snr_orders(sim.spectrograph, sim.ao_system, sim.filt, sim.star,
#                          snrtype='res_element', mode='peak')
#
# The functions keep taking plain domain objects so that something built by
# hand -- a Spectrograph that never came from a config -- can still be
# plotted. The methods just fill in the scene.
#
# Every plot returns its matplotlib (fig, ax) and writes a file only when
# given a savepath, so they compose in a notebook instead of dumping PNGs.
#
# Plots that need data the repo does not ship, or that are simply broken,
# live in references/plot_references.py and are not imported here.

import numpy as np
from scipy import interpolate
import matplotlib.pylab as plt
from astropy.io import fits

from dataclasses import replace

from specsim.paths import DATA_DIR
from specsim.spectrograph import get_order_bounds
from specsim.trackingcamera import get_tracking_band
from specsim.bandpass import Bandpass, YJHK
from specsim.star import Star
from specsim.functions import *

# Anchored to the specsim tree, matching how configs/instruments/*.yaml paths
# are resolved, so plots work from any working directory. Output paths stay
# relative: they belong wherever the user is running, not in the source tree.
DATAPATH = DATA_DIR


##############################################################
# The figures
###############################################################

def plot_snr(spectrograph,ao_system,filt,star,snrtype='pixel',savepath=None,bands=YJHK):
	"""
	Plot SNR vs. wavelength for the whole spectrum computed by
	.observe(), to check the overall SNR level and its shape across the
	spectrograph bandpass for a given AO mode/exposure/star setup.

	Plots SNR (either spectrograph.snr per pixel or
	spectrograph.snr_res_element per resolution element) vs. wavelength
	[nm], with a dashed horizontal reference line at SNR=30, x-axis
	limited to 970-2500nm, a title giving the AO mode, filter
	band/magnitude, exposure time [hr], and Teff, and a secondary y-axis
	showing the y/J/H/K filter bands as shaded regions with text labels.

	Parameters
	----------
	spectrograph : specsim.spectrograph.Spectrograph
		already .load() and .observe(); uses .darknoise, .v, .snr,
		.v_res_element, .snr_res_element, .texp
	ao_system : specsim.aosystem.AOSystem
		already .select(); uses .mode_chosen (title) and .mode (filename)
	filt : specsim.bandpass.Bandpass
		uses .band
	star : specsim.star.Star
		uses .params.mag/.teff
	snrtype : str
		'pixel' selects per-pixel SNR (spectrograph.snr vs spectrograph.v);
		'res_element' selects per-resolution-element SNR
		(spectrograph.snr_res_element vs spectrograph.v_res_element); any
		other value prints an error message and returns without plotting
		(default 'pixel')

	savepath : str or None
		directory to write the figure into. None (the default) returns
		the figure without writing anything

	bands : dict
		band name -> [lo,hi] wavelength [nm] edges used to shade the
		y/J/H/K bands (default specsim.bandpass.YJHK)

	Returns
	-------
	fig, ax
		the created figure and its axes. Written to
		'<savepath>/snr_<ao_system.mode>_<filt.band>mag_<star.params.mag>_texp_<spectrograph.texp>s_dark_<spectrograph.darknoise>.png'
		only if savepath is given.
	"""
	fig, ax = plt.subplots(1,1, figsize=(10,8))
	if snrtype =='pixel':  ax.plot(spectrograph.v,spectrograph.snr)
	elif snrtype=='res_element': ax.plot(spectrograph.v_res_element,spectrograph.snr_res_element)
	else: print('Choose pixel or res_element for snrtype'); return
	ax.set_ylabel('SNR')
	ax.set_xlabel('Wavelength (nm)')
	ax.set_title('AO Mode: %s, %s=%s, t=%shr, Teff=%sK'%(ao_system.mode_chosen,\
			filt.band,round(star.params.mag,1),np.round(spectrograph.texp/3600,2),\
			int(star.params.teff)))
	ax.axhline(y=30,color='k',ls='--')
	#plt.legend()
	# duplicate axis to plot filter response
	ax2 = ax.twinx()
	# plot band
	ax2.fill_between(bands['y'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
	ax2.text(20+np.min(bands['y']),0.9, 'y')
	ax2.fill_between(bands['J'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
	ax2.text(50+np.min(bands['J']),0.9, 'J')
	ax2.fill_between(bands['H'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
	ax2.text(50+np.min(bands['H']),0.9, 'H')
	ax2.fill_between(bands['K'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
	ax2.text(50+np.min(bands['K']),0.9, 'K')
	ax2.set_ylim(0,1)
	ax.set_xlim(970,2500)
	figname = 'snr_%s_%smag_%s_texp_%ss_dark_%s.png' %(ao_system.mode,filt.band,star.params.mag,spectrograph.texp,spectrograph.darknoise)
	if savepath: plt.savefig(savepath + figname)

	return fig, ax


def plot_snr_orders(spectrograph,ao_system,filt,star,snrtype='res_element',mode='mean',height=0.055,savepath=None,bands=YJHK):
	"""
	Plot per-order SNR (mean or peak) vs. order center wavelength, to
	compare SNR across the spectrograph's echelle orders in a single
	summary curve rather than the full per-pixel spectrum.

	Uses get_order_value to collapse the SNR spectrum
	(spectrograph.snr or spectrograph.snr_res_element, depending on
	snrtype) into a peak and mean SNR value per order, using
	spectrograph.order_bounds_file to define order boundaries. Plots the
	chosen statistic (snr_peaks or snr_means) vs. order center wavelength
	cen_lam [nm], with a title giving AO mode, Teff, filter
	band/magnitude, and exposure time [hr], x-axis limited to
	970-2500nm, y-axis limited to (0, max+10), the y/J/H/K filter bands
	shaded on the same axis, and the 1333-1500nm gap whited out.

	Parameters
	----------
	spectrograph : specsim.spectrograph.Spectrograph
		already .load() and .observe(); uses .order_bounds_file, .darknoise,
		.v, .snr, .v_res_element, .snr_res_element, .texp
	ao_system : specsim.aosystem.AOSystem
		uses .mode
	filt : specsim.bandpass.Bandpass
		uses .band
	star : specsim.star.Star
		uses .params.teff/.mag

	snrtype : str
		'pixel' selects per-pixel SNR (spectrograph.snr, spectrograph.v)
		as the input spectrum; 'res_element' selects
		per-resolution-element SNR (spectrograph.snr_res_element,
		spectrograph.v_res_element) (default 'res_element')

	mode : str
		plots SNR as either the average ('mean') or the peak ('peak')
		of each order (default 'mean')

	height : float
		accepted as a parameter but not referenced anywhere in the
		function body (default 0.055)

	savepath : str or None
		directory to write the figure into. None (the default) returns
		the figure without writing anything

	bands : dict
		band name -> [lo,hi] wavelength [nm] edges used to shade the
		y/J/H/K bands (default specsim.bandpass.YJHK)

	Returns
	-------
	cen_lam, snr_peaks, snr_means : arrays
		order center wavelengths [nm] and the per-order peak/mean SNR
		values computed by get_order_value. The figure is also
		saved to
		'<savepath>/snr_<ao_system.mode>_<filt.band>mag_<star.params.mag>_texp_<spectrograph.texp>s_dark_<spectrograph.darknoise>.png'
	"""
	if snrtype=='pixel': cen_lam, snr_peaks,snr_means = get_order_value(spectrograph.v,spectrograph.snr,spectrograph.order_bounds_file)
	if snrtype=='res_element':cen_lam, snr_peaks,snr_means = get_order_value(spectrograph.v_res_element,spectrograph.snr_res_element,spectrograph.order_bounds_file)

	fig, ax = plt.subplots(1,1, figsize=(8,6))
	if mode=='peak': ax.plot(cen_lam, snr_peaks,lw=2)
	elif mode=='mean': ax.plot(cen_lam, snr_means,lw=2)
	ax.set_ylabel('SNR')
	ax.set_xlabel('Wavelength (nm)')
	ax.set_title('AO Mode: %s, T$_{eff}$=%sK, %s=%s, t=%shr'%(ao_system.mode,star.params.teff,filt.band,star.params.mag,round(spectrograph.texp/3600,2)))
	#ax.axhline(y=30,color='k',ls='--')
	figname = 'snr_%s_%smag_%s_texp_%ss_dark_%s.png' %(ao_system.mode,filt.band,star.params.mag,spectrograph.texp,spectrograph.darknoise)

	# duplicate axis to plot filter response
	# plot band
	ax.fill_between(bands['y'],0,np.max(snr_peaks)+10,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(20+np.min(bands['y']),0.09, 'y')
	ax.fill_between(bands['J'],0,np.max(snr_peaks)+10,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(50+np.min(bands['J']),0.09, 'J')
	ax.fill_between(bands['H'],0,np.max(snr_peaks)+10,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(50+np.min(bands['H']),0.09, 'H')
	ax.fill_between(bands['K'],0,np.max(snr_peaks)+10,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(50+np.min(bands['K']),0.09, 'K')
	ax.set_xlim(970,2500)
	ax.set_ylim(0,np.max(snr_peaks)+10)
	ax.fill_between([1333,1500],0,np.max(snr_peaks)+10,facecolor='white',zorder=100)

	if savepath: plt.savefig(savepath + figname)

	# the plotted numbers are spectrograph.order_cens/.snr_max_orders/.snr_mean_orders
	return fig, ax


def plot_spec_background(spectrograph,star,filt,savepath=None,bands=YJHK):
	"""
	Plot the spectrograph's instrument and sky backgrounds vs.
	wavelength, to inspect the background photon rate the science
	spectrum sits on top of across the spectrograph bandpass.

	Plots spectrograph.inst_bg_ph (blue) and spectrograph.sky_bg_ph
	(black) [phot/s] vs. spectrograph.v [nm], with a
	dashed reference line at y=0.5, x-axis limited to 950-2450nm, y-axis
	limited to (-0.001,0.6), and a secondary y-axis showing the y/J/H/K
	filter bands as shaded regions with text labels.

	Parameters
	----------
	spectrograph : specsim.spectrograph.Spectrograph
		already .load() and .observe(); uses .v, .inst_bg_ph, .sky_bg_ph
	star : specsim.star.Star
		uses .params.teff/.mag
	filt : specsim.bandpass.Bandpass
		uses .band

	savepath : str or None
		directory to write the figure into. None (the default) returns
		the figure without writing anything

	bands : dict
		band name -> [lo,hi] wavelength [nm] edges used to shade the
		y/J/H/K bands (default specsim.bandpass.YJHK)

	Returns
	-------
	fig, ax
		the created figure and its axes. Written to
		'<savepath>/noise_flux_<star.params.teff>K_<filt.band>_<star.params.mag>mag.png'
		only if savepath is given (same filename pattern as
		plot_track_background, so calling both with the same
		savepath/star parameters will overwrite one another).
	"""
	col_table = plt.get_cmap('Spectral_r')
	fig, ax = plt.subplots(1,figsize=(7,4),sharex=True)
	axs = [ax,]
	plt.subplots_adjust(bottom=0.15,hspace=0.1,left=0.15,right=0.85,top=0.85)

	axs[0].plot([950,2400],[0.5,0.5],'k--',lw=0.7)
	#axs[0].fill_between([1450,2400],0,1000,facecolor='gray',alpha=0.2)
	#axs[0].fill_between([980,1330],0,1000,facecolor='gray',alpha=0.2)
	axs[0].grid('True')
	axs[0].set_xlim(950,2450)
	#axs[1].set_ylabel('Sky Bkg \n(phot/nm/s)')
	axs[0].set_ylim(-0.001,0.6)
	#axs[1].set_ylim(-0,20)
	#axs[1].plot(star.v,spectrograph.sky_bg_ph,'m',alpha=0.5,zorder=100,label='Sky Background')
	axs[0].plot(spectrograph.v,spectrograph.inst_bg_ph,'b',lw=2,alpha=0.7,zorder=100,label='Instrument Background')
	axs[0].plot(spectrograph.v,spectrograph.sky_bg_ph,'k',lw=2,alpha=0.7,zorder=100,label='Sky Background')
	axs[0].set_xlabel('Wavelength [nm]')
	axs[0].legend()
	axs[0].set_ylabel('Background Flux \n(phot/s)')

	# plot band
	for ax in axs:
		ax2 = ax.twinx()
		ax2.fill_between(bands['y'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
		ax2.text(20+np.min(bands['y']),0.9, 'y')
		ax2.fill_between(bands['J'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
		ax2.text(50+np.min(bands['J']),0.9, 'J')
		ax2.fill_between(bands['H'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
		ax2.text(50+np.min(bands['H']),0.9, 'H')
		ax2.fill_between(bands['K'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
		ax2.text(50+np.min(bands['K']),0.9, 'K')
		ax2.set_ylim(0.1,1)

	if savepath: plt.savefig(savepath + 'noise_flux_%sK_%s_%smag.png'%(star.params.teff,filt.band,star.params.mag))

	return fig, ax

	#np.savetxt('inst_background.txt',np.vstack((spectrograph.v,spectrograph.inst_bg_ph)).T,header='wave[nm],bkg[ph/s]')
	#np.savetxt('sky_background.txt',np.vstack((spectrograph.v,spectrograph.sky_bg_ph)).T,header='wave[nm],bkg[ph/s]')


def plot_rv_err(spectrograph,rv_result,atmosphere,star,filt,savepath=None,text_pos=0,tag='test'):
	"""
	Plot per-order SNR/pixel and per-order RV precision vs. wavelength,
	side by side in two vertically stacked panels, to compare achievable
	RV precision and SNR across the spectrograph's wavelength range for
	a given star/exposure setup.

	Top panel: SNR per pixel (spectrograph.snr_res_element/sqrt(res_samp))
	vs. wavelength [nm] for each order, colored by order center wavelength
	(Spectral_r colormap), with telluric absorption (atmosphere.s) and
	total spectrograph throughput (spectrograph.ytransmit) overplotted on a
	secondary y-axis (Transmission).
	Bottom panel: RV precision per order (rv_result.rv_order) [m/s] vs.
	order center wavelength (spectrograph.order_cens), with a dashed line at
	the spectrograph RV floor (spectrograph.rv_floor), gray shading over the
	1450-2400nm and 980-1330nm bands, and text annotations giving the
	combined yJ-band and HK-band RV precision (quadrature sum with the
	RV floor).

	Parameters
	----------
	spectrograph : specsim.spectrograph.Spectrograph
		already .load() and .observe(); uses .rv_floor, .order_cens, .res_samp,
		.ytransmit, .v_res_element, .snr_res_element, .order_inds, .texp
	rv_result : specsim.analyze.RVPrecisionResult
		from Analyze.rv_precision(); uses .rv_order
	atmosphere : specsim.atmosphere.Atmosphere
		already .load(); uses .v, .s
	star : specsim.star.Star
		the on-axis star; uses .params.mag/.teff/.vsini and .v (for the
		throughput overplot's x-axis)
	filt : specsim.bandpass.Bandpass
		uses .band
	savepath : str or None
		directory to write the figure into. None (the default) returns
		the figure without writing anything
	text_pos : float
		y-axis position (in RV precision units, m/s) at which the yJ/HK
		RV precision text annotations are placed in the bottom panel
		(default 0)
	tag : str
		label used in the saved filename in place of the old so.run.tag
		(default 'test')

	Returns
	-------
	fig, axs : matplotlib Figure and array of Axes
		the created figure and its two subplots. If savepath is given, the
		figure is also written to
		'<savepath>/RV_precision_<tag>_<star.params.teff>K_<filt.band>mag<star.params.mag>_<spectrograph.texp>s_vsini<star.params.vsini>kms.png'
	"""
	col_table = plt.get_cmap('Spectral_r')
	fig, axs = plt.subplots(2,figsize=(7,7),sharex=True)
	plt.subplots_adjust(bottom=0.15,hspace=0.1,left=0.15,right=0.85,top=0.85)

	axs[1].plot([950,2400],[spectrograph.rv_floor,spectrograph.rv_floor],'k--',lw=0.7)
	axs[1].fill_between([1450,2400],0,1e10,facecolor='gray',alpha=0.2)
	axs[1].fill_between([980,1330],0,1e10,facecolor='gray',alpha=0.2)
	axs[1].grid('True')
	dv_vals = rv_result.rv_order
	max_y_lim = 3*np.median(dv_vals[np.where(~np.isinf(dv_vals))])
	if np.isnan(max_y_lim): max_y_lim = 1
	axs[1].set_ylim(0,max_y_lim)
	axs[1].set_xlim(950,2400)
	axs[1].set_ylabel(r'$\sigma_{RV}$ [m/s]')
	axs[1].set_xlabel('Wavelength [nm]')

	axs[0].set_ylabel('SNR/pixel')
	axs[0].set_title('M$_%s$=%s, T$_{eff}$=%sK,\n $t_{exp}$=%ss, vsini=%skm/s'%(filt.band,star.params.mag,int(star.params.teff),int(spectrograph.texp),star.params.vsini))

	axs[0].grid('True')
	ax2 = axs[0].twinx()
	ax2.plot(atmosphere.v,atmosphere.s,'gray',alpha=0.5,zorder=-100,label='Telluric Absorption')
	ax2.plot(star.v,spectrograph.ytransmit,'k',alpha=0.5,zorder=-100,label='Total Throughput')
	ax2.set_ylabel('Transmission',fontsize=12)
	for i,lam_cen in enumerate(spectrograph.order_cens):
		wvl_norm = (lam_cen - 900.) / (2500. - 900.)
		axs[0].plot(spectrograph.v_res_element[spectrograph.order_inds[i]],spectrograph.snr_res_element[spectrograph.order_inds[i]]/np.sqrt(spectrograph.res_samp),zorder=200,color=col_table(wvl_norm))
		axs[1].plot(lam_cen,rv_result.rv_order[i],'o',zorder=100,color=col_table(wvl_norm),markeredgecolor='k')

	sub_yj = rv_result.rv_order[np.where((rv_result.rv_order!=np.inf) & (spectrograph.order_cens < 1400))[0]]
	sub_hk = rv_result.rv_order[np.where((rv_result.rv_order!=np.inf) & (spectrograph.order_cens > 1400))[0]]
	rvmed_yj = np.sqrt(np.sum(rv_result.rv_order[np.where((rv_result.rv_order!=np.inf) & (spectrograph.order_cens < 1400))[0]]**2))/np.sum(sub_yj)
	rvmed_hk = np.median(rv_result.rv_order[np.where((rv_result.rv_order!=np.inf) & (spectrograph.order_cens > 1400))[0]])
	dv_yj = 1. / (np.nansum(1./sub_yj**2.))**0.5	#
	dv_hk = 1. / (np.nansum(1./sub_hk**2.))**0.5	#
	dv_yj_tot = (spectrograph.rv_floor**2 +dv_yj**2.)**0.5	#
	dv_hk_tot = (spectrograph.rv_floor**2 +dv_hk**2.)**0.5	# #
	# 2*np.median(rv_result.rv_order)
	axs[1].text(1050,text_pos,r'$\sigma_{yJ}$=%sm/s'%round(dv_yj_tot,1),fontsize=12,zorder=101)
	axs[1].text(1500,text_pos,r'$\sigma_{HK}$=%sm/s'%round(dv_hk_tot,1),fontsize=12,zorder=101)
	ax2.legend(fontsize=8,loc=1)
	if savepath:
		plt.savefig(savepath + 'RV_precision_%s_%sK_%smag%s_%ss_vsini%skms.png'%(tag,star.params.teff,filt.band,star.params.mag,spectrograph.texp,star.params.vsini))

	return fig,axs


def plot_telluric_mask(spectrograph,rv_result,atmosphere,savepath=None):
	"""
	Not tested.

	Plot the telluric mask alongside the telluric and stellar spectra
	over a narrow wavelength window (2192-2198nm), to visually check
	which wavelengths get masked out due to telluric absorption.

	Plots, all vs. wavelength [nm]:
	- inverted telluric mask (1 - rv_result.telluric_mask) as a filled
	  black region labeled 'Masked'
	- telluric spectrum labeled 'Telluric' (atmosphere.s interpolated
	  onto spectrograph.v; the exact intermediate the old so.obs.s_tel
	  held -- a degraded/resampled, continuum-normalized telluric-only
	  spectrum -- isn't retained by Analyze.rv_precision, so
	  this is an approximation of the same shape for the visual check)
	- normalized stellar spectrum (spectrograph.s/max(spectrograph.s))
	  labeled 'Stellar'

	Parameters
	----------
	spectrograph : specsim.spectrograph.Spectrograph
		already .load() and .observe(); uses .v, .s
	rv_result : specsim.analyze.RVPrecisionResult
		from Analyze.rv_precision(); uses .telluric_mask
	atmosphere : specsim.atmosphere.Atmosphere
		already .load(); uses .v, .s

	Returns
	-------
	fig, ax
		the created figure and its axes. Written to
		'<savepath>/telluric_mask.png' only if savepath is given.
	"""
	s_tel = np.interp(spectrograph.v,atmosphere.v,atmosphere.s)
	fig, ax = plt.subplots(1,1)
	plt.fill_between(spectrograph.v,1-rv_result.telluric_mask,facecolor='k',alpha=0.8,label='Masked')
	plt.plot(spectrograph.v,s_tel,label='Telluric')
	#plt.plot(spectrograph.v,20*all_w/np.max(all_w),label='IC')
	plt.plot(spectrograph.v,spectrograph.s/np.max(spectrograph.s),'k',label='Stellar')
	plt.xlim(2192,2198)
	plt.legend()
	plt.xlabel('Wavelength (nm)')
	plt.subplots_adjust(bottom=0.15)
	plt.ylabel('Flux (arb. units)')

	if savepath: plt.savefig(savepath + 'telluric_mask.png')

	return fig, ax


def plot_coupling(spectrograph,savepath=None,bands=YJHK):
	"""
	Plot the fiber coupling efficiency vs. wavelength, to inspect how
	coupling efficiency varies across the spectrograph bandpass.

	Plots spectrograph.coupling vs. spectrograph.xtransmit [nm], with a
	dashed horizontal line at y=30 (note: this is likely a leftover from
	an SNR plot, since coupling is a fraction typically <=1, so the line
	falls outside the visible y-range), x-axis limited to 970-2500nm,
	y-axis limited to (0, peak coupling), a grid, and the y/J/H/K
	filter bands shaded on the same axis with text labels.

	Parameters
	----------
	spectrograph : specsim.spectrograph.Spectrograph
		already .load(); uses .xtransmit, .coupling

	savepath : str or None
		directory to write the figure into. None (the default) returns
		the figure without writing anything

	bands : dict
		band name -> [lo,hi] wavelength [nm] edges used to shade the
		y/J/H/K bands (default specsim.bandpass.YJHK)

	Returns
	-------
	fig, ax
		the created figure and its axes. Written to
		'<savepath>/coupling_throughput.png' only if savepath is given.
	"""
	fig, ax = plt.subplots(1,1, figsize=(10,8))
	#ax.plot(spectrograph.xtransmit,spectrograph.ytransmit)
	ax.plot(spectrograph.xtransmit,spectrograph.coupling)
	peak = np.max(spectrograph.coupling)

	ax.set_ylabel('Coupling')
	ax.set_xlabel('Wavelength (nm)')
	ax.axhline(y=30,color='k',ls='--')
	figname = 'coupling_throughput.png'
	# duplicate axis to plot filter response
	# plot band
	ax.fill_between(bands['y'],0,peak,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(20+np.min(bands['y']),0.09, 'y')
	ax.fill_between(bands['J'],0,peak,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(50+np.min(bands['J']),0.09, 'J')
	ax.fill_between(bands['H'],0,peak,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(50+np.min(bands['H']),0.09, 'H')
	ax.fill_between(bands['K'],0,peak,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(50+np.min(bands['K']),0.09, 'K')
	ax.set_xlim(970,2500)
	plt.grid()
	ax.set_ylim(0,peak)
	if savepath: plt.savefig(savepath + figname)

	return fig, ax


def plot_base_throughput(spectrograph,savepath=None,bands=YJHK):
	"""
	Plot the spectrograph base throughput (excluding fiber coupling) vs.
	wavelength, to inspect the shape of the non-coupling throughput
	budget across the spectrograph bandpass.

	Plots spectrograph.base_throughput vs. spectrograph.xtransmit [nm], with
	a dashed horizontal line at y=30 (note: this is likely a leftover
	from an SNR plot, since base_throughput is a fraction typically
	<=1, so the line falls outside the visible y-range), x-axis limited
	to 970-2500nm, y-axis limited to (0, peak throughput), a grid, and
	the y/J/H/K filter bands shaded on the same axis with text labels.

	Parameters
	----------
	spectrograph : specsim.spectrograph.Spectrograph
		already .load(); uses .xtransmit, .base_throughput

	savepath : str or None
		directory to write the figure into. None (the default) returns
		the figure without writing anything

	bands : dict
		band name -> [lo,hi] wavelength [nm] edges used to shade the
		y/J/H/K bands (default specsim.bandpass.YJHK)

	Returns
	-------
	fig, ax
		the created figure and its axes. Written to
		'<savepath>/base_throughput.png' only if savepath is given.
	"""
	fig, ax = plt.subplots(1,1, figsize=(10,8))
	ax.plot(spectrograph.xtransmit,spectrograph.base_throughput)
	peak = np.max(spectrograph.base_throughput)

	ax.set_ylabel('Base Throughput')
	ax.set_xlabel('Wavelength (nm)')
	ax.axhline(y=30,color='k',ls='--')
	figname = 'base_throughput.png'
	# duplicate axis to plot filter response
	# plot band
	ax.fill_between(bands['y'],0,peak,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(20+np.min(bands['y']),0.09, 'y')
	ax.fill_between(bands['J'],0,peak,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(50+np.min(bands['J']),0.09, 'J')
	ax.fill_between(bands['H'],0,peak,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(50+np.min(bands['H']),0.09, 'H')
	ax.fill_between(bands['K'],0,peak,facecolor='k',edgecolor='black',alpha=0.1)
	ax.text(50+np.min(bands['K']),0.09, 'K')
	ax.set_xlim(970,2500)
	plt.grid()
	ax.set_ylim(0,peak)
	if savepath: plt.savefig(savepath + figname)

	return fig, ax


def plot_throughput(spectrograph, star, filt, ao_system, savepath=None):
    """
    Plot fiber coupling efficiency, base throughput (everything but
    coupling), and total throughput vs wavelength for a single simulation
    run, and save the figure to disk. Draws a horizontal 5% reference line
    for quick readout of where the total throughput crosses that threshold.

    inputs
    ------
    spectrograph : specsim.spectrograph.Spectrograph
        already .load() and .observe(); uses .coupling, .base_throughput,
        .ytransmit, .texp
    star : specsim.star.Star
        the on-axis star; uses .v (wavelength grid) and .params.mag/.teff
    filt : specsim.bandpass.Bandpass
        uses .band
    ao_system : specsim.aosystem.AOSystem
        uses .mode (the requested mode, e.g. 'auto' -- not .mode_chosen)
    savepath : str or None
        directory to write the figure into. None (the default) returns
        the figure without writing anything

    outputs
    -------
    None
        Draws the figure on a new matplotlib figure/axes and saves it to
        '<savepath>/throughput_<ao_system.mode>_<filt.band>mag_<star.params.mag>_Teff_<star.params.teff>_texp_<spectrograph.texp>s.png'
    """
    fig, ax = plt.subplots(1,1, figsize=(7,4))
    plt.plot(star.v,spectrograph.coupling,label='Coupling Only')
    plt.plot(star.v,spectrograph.base_throughput,label='All But Coupling')
    plt.plot(star.v,spectrograph.ytransmit,'k',label='Total Throughput')
    plt.ylabel('Transmission')
    plt.xlabel('Wavelength (nm)')
    plt.title('%s=%s, Teff=%s, AO mode: %s'%(filt.band,int(star.params.mag),int(star.params.teff),ao_system.mode))
    plt.subplots_adjust(bottom=0.15)
    plt.axhline(y=0.05,color='m',ls='--',label='5%')
    plt.legend()
    plt.grid()
    figname = 'throughput_%s_%smag_%s_Teff_%s_texp_%ss.png' %(ao_system.mode,filt.band,star.params.mag,star.params.teff,int(spectrograph.texp))
    if savepath: plt.savefig(savepath + figname)

    return fig, ax


def plot_track_background(star,tracking_camera,filt,savepath=None,bands=YJHK):
	"""
	Plot tracking-camera sky background, instrument background, and
	source signal vs. wavelength in three stacked panels, to compare
	the relative contribution of each noise/signal source across the
	tracking camera's wavelength range.

	Top panel: sky background (tracking_camera.sky_bg_spec) [phot/nm/s]
	vs. wavelength [nm], with a dashed reference line at y=0.5 and gray
	shading over the 1450-2400nm and 980-1330nm bands, y-axis limited
	to (0,1000).
	Middle panel: instrument background (tracking_camera.inst_bg_spec)
	[phot/nm/s], y-axis limited to (0,20).
	Bottom panel: source photon rate
	(tracking_camera.signal_spec/tracking_camera.texp) [phot/nm/s].
	Each panel has a secondary y-axis showing the y/J/H/K filter bands
	as shaded regions with text labels. Title gives filter band,
	magnitude, and Teff.

	Parameters
	----------
	star : specsim.star.Star
		uses .v (wavelength grid) and .params.mag/.teff
	tracking_camera : specsim.tracking_camera.TrackingCamera
		already .observe(); uses .sky_bg_spec, .inst_bg_spec, .signal_spec, .texp
	filt : specsim.bandpass.Bandpass
		uses .band

	savepath : str or None
		directory to write the figure into. None (the default) returns
		the figure without writing anything

	bands : dict
		band name -> [lo,hi] wavelength [nm] edges used to shade the
		y/J/H/K bands (default specsim.bandpass.YJHK)

	Returns
	-------
	fig, axs
		the created figure and its three axes. Written to
		'<savepath>/noise_flux_<star.params.teff>K_<filt.band>_<star.params.mag>mag.png'
		only if savepath is given.
	"""
	col_table = plt.get_cmap('Spectral_r')
	fig, axs = plt.subplots(3,figsize=(7,9),sharex=True)
	plt.subplots_adjust(bottom=0.15,hspace=0.1,left=0.15,right=0.85,top=0.85)

	axs[0].plot([950,2400],[0.5,0.5],'k--',lw=0.7)
	axs[0].fill_between([1450,2400],0,1000,facecolor='gray',alpha=0.2)
	axs[0].fill_between([980,1330],0,1000,facecolor='gray',alpha=0.2)
	axs[0].grid('True')
	axs[0].set_xlim(950,2400)
	axs[0].set_ylabel('Sky Bkg \n(phot/nm/s)')
	axs[1].set_ylabel('Instrument Bkg \n(phot/nm/s)')
	axs[2].set_ylabel('Source Photons \n (phot/nm/s)')
	axs[2].set_xlabel('Wavelength [nm]')
	axs[0].set_ylim(-0,1000)
	axs[1].set_ylim(-0,20)
	axs[0].plot(star.v,tracking_camera.sky_bg_spec,'b',alpha=0.5,zorder=100,label='Sky Background')
	axs[1].plot(star.v,tracking_camera.inst_bg_spec,'m',lw=2,alpha=0.5,zorder=100,label='Instrument Background')
	axs[2].plot(star.v,tracking_camera.signal_spec/tracking_camera.texp,'g',alpha=0.5,zorder=100,label='Source Photons')

	#ax2.fill_between(filt.x,filt.y,facecolor='gray',edgecolor='black',alpha=0.2)
	#ax2.set_ylabel('Filter Response')
	# plot band
	for ax in axs:
		ax2 = ax.twinx()
		ax2.fill_between(bands['y'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
		ax2.text(20+np.min(bands['y']),0.9, 'y')
		ax2.fill_between(bands['J'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
		ax2.text(50+np.min(bands['J']),0.9, 'J')
		ax2.fill_between(bands['H'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
		ax2.text(50+np.min(bands['H']),0.9, 'H')
		ax2.fill_between(bands['K'],0,1,facecolor='k',edgecolor='black',alpha=0.1)
		ax2.text(50+np.min(bands['K']),0.9, 'K')
		ax2.set_ylim(0,1)

	axs[0].set_title('Tracking Camera Noise \n  %s mag = %s, Teff=%sK '%(filt.band,star.params.mag,int(star.params.teff)))
	#plt.savefig('./output/trackingcamera/noise_flux_%sK_%s_%smag.pdf'%(star.params.teff,filt.band,star.params.mag))
	if savepath: plt.savefig(savepath + 'noise_flux_%sK_%s_%smag.png'%(star.params.teff,filt.band,star.params.mag))

	return fig, axs


def plot_tracking_bands(star,atmosphere,ao_system,trackbands=['J','JHgap','H'],plot_telluric=True,savepath=None):
	"""
	Plot the tracking camera's filter bandpass profiles together with
	the (degraded-resolution) stellar spectrum and throughput-weighted
	flux, to compare where each tracking band sits relative to the
	star's flux and to show what fraction of J-band flux each band
	captures.

	For each band in trackbands, plots the band's transmission profile
	(from instrument.get_tracking_band) vs. wavelength [nm] as a filled
	curve, labeled with the band name (or 'JH Gap' for 'JHgap') and
	annotated with the percentage of J-band-normalized in-band flux it
	captures. Also overplots the degraded-resolution (R~2000) normalized
	stellar spectrum and the throughput x flux product, shades a
	500-970nm 'Visible WFS' region, and (if plot_telluric) overplots a
	degraded telluric transmission curve.

	Note: this doesn't need a live TrackingCamera -- the old
	so.track.ytransmit stood in for a rough throughput scaling in the
	"Throughput x Normalized Flux" curve, which this replaces with
	ao_system.pywfs_dichroic (the AO dichroic shape), since building a
	full TrackingCamera just for that illustrative curve would add an
	unnecessary dependency. The old `plot_telluric` name was previously
	an undefined module-level global (a bug -- calling this function
	always raised NameError there); it's now a real parameter.

	Parameters
	----------
	star : specsim.star.Star
		uses .v, .s, .params.teff
	atmosphere : specsim.atmosphere.Atmosphere
		already .load(); uses .v, .s
	ao_system : specsim.aosystem.AOSystem
		already .select(); uses .pywfs_dichroic

	trackbands : list of str
		names of tracking camera bands to plot, passed to
		instrument.get_tracking_band (default ['J','JHgap','H'])

	plot_telluric : bool
		if True, overplot a degraded telluric transmission curve
		(default True)

	savepath : str or None
		directory to write the figure into. None (the default) returns
		the figure without writing anything

	Returns
	-------
	fig, ax
		the created figure and its axes. Written to
		'<savepath>/tracking_camera_filter_assumptions_<star.params.teff>K.png'
		at dpi=500, only if savepath is given.
	"""
	#trackbands=['y','Jplus','H','K'] #['J','JHgap','H'] #'Hplus50','Jplus']#['y',

	spectrum = ao_system.pywfs_dichroic * atmosphere.s * star.s/np.max(star.s) / 1.5
	spec_lores = degrade_spec(star.v[::10], spectrum[::10], 2000)
	star_lores = degrade_spec(star.v[::10], star.s[::10]/np.max(star.s), 2000)

	fig, ax = plt.subplots(1,1, figsize=(8,5))
	for band in trackbands:
		print(band)
		bandpass, center_wavelength = get_tracking_band(star.v,band)
		p = plt.plot(star.v[::100],bandpass[::100],linewidth=1)
		plt.fill_between(star.v,-1,bandpass,alpha=0.1,facecolor=p[0].get_color(),edgecolor=p[0].get_color())
		if band!='JHgap': plt.text(center_wavelength-10, np.max(bandpass),band,c=p[0].get_color())
		if band=='JHgap': plt.text(center_wavelength-50, 0.95,' JH\nGap',c=p[0].get_color())

	# get J band
	Jbandpass, center_wavelength = get_tracking_band(star.v,'J')
	sumflux_J = trapezoid(spectrum[np.where(Jbandpass>0.1)],star.v[np.where(Jbandpass>0.1)])
	for i,band in enumerate(trackbands):
		bandpass, center_wavelength = get_tracking_band(star.v,band)
		sumflux = trapezoid(spectrum[np.where(bandpass>0.1)],star.v[np.where(bandpass>0.1)])
		if i%2==0: plt.text(center_wavelength-50, 0.8*np.max(bandpass),str(round(100*sumflux/sumflux_J,1))+'%',fontsize=10)
		if i%2==1: plt.text(center_wavelength-50, 0.9*np.max(bandpass),str(round(100*sumflux/sumflux_J,1))+'%',fontsize=10)

	plt.fill_between([500,970],0,2,alpha=0.1,facecolor='m')
	plt.text(550, 0.95,'Visible\nWFS',c='m')

	plt.plot(star.v[::10],star_lores,'k',zorder=-100,label='T=%sK'%star.params.teff)
	plt.plot(star.v[::10],spec_lores,'gray',alpha=0.8,zorder=-101,label='Throughput x \n Normalized Flux')
	plt.ylim(0,1.15)
	plt.title('Tracking Camera Filter Profiles')
	plt.xlabel('Wavelength (nm)')
	plt.ylabel('Relative Transmission')
	plt.legend(fontsize=10,loc=7)

	if plot_telluric:
		ytel = degrade_spec(atmosphere.v,atmosphere.s,4000)
		plt.plot(atmosphere.v[::100],ytel[::100],'gray',alpha=0.3)

	if savepath: plt.savefig(savepath + 'tracking_camera_filter_assumptions_%sK.png'%star.params.teff,dpi=500)

	return fig, ax


def plot_doppler_spectrographs(sim):
	"""
	Make figures to add to Sam's "cool RV landscape" plot.

	Note: this used to reload './configs/hispec_snr.cfg' internally and
	widen the wavelength range to 370-2650nm regardless of what was passed
	in. Now it uses the already-built Simulate passed in as-is -- to
	reproduce the original 370-2650nm range, build `sim` from a
	Spectrograph(l0=370, l1=2650, ...) before calling this. Produces two
	black-background figures:
	1. M star (Teff=2500K, scaled x2) and G star (Teff=5800K) spectra
	   vs. wavelength [nm], both at H=10 mag, with y limited to (-10,5000).
	2. Telluric transmission vs. wavelength [nm] (visible portion from a
	   PSG telluric FITS file spliced with the NIR portion from
	   sim.atmosphere.s), with y limited to (-2,2), overplotted with
	   Johnson R, CFHT y, and 2MASS J/H/K filter transmission curves (each
	   scaled by 0.5).

	Parameters
	----------
	sim : specsim.simulate.Simulate
		an already-built scene; uses sim.x, sim.star (for its
		StarParams -- teff/mag are overridden to build the M/G
		comparison stars), sim.filt, sim.atmosphere, sim.filter_path,
		sim.zp_file

	Returns
	-------
	fig, ax
		the created figure and its axes. Nothing is written to disk.
	"""
	# plot m star and g star (re-loaded at fixed teff/mag off the same model grid/filter as sim.star)
	mstar_params = replace(sim.star.params, teff=2500, mag=10)
	mstar = Star(mstar_params).load(sim.x, sim.filt).s
	gstar_params = replace(sim.star.params, teff=5800, mag=10)
	gstar = Star(gstar_params).load(sim.x, sim.filt).s

	fig, ax = plt.subplots(1,1, figsize=(15,4),facecolor='black')
	ax.set_facecolor('black')
	ax.plot(sim.x,mstar*2,'firebrick',lw=0.5)
	ax.plot(sim.x,gstar,'royalblue',lw=0.5)
	ax.set_ylim(-10,5000)
	ax.set_xlim(380,2650)

	#tellurics
	tel_nir = sim.atmosphere.s.copy()
	data = fits.getdata(DATAPATH + 'telluric/psg_out_2015.06.17_l0_380nm_l1_900nm_res_0.002nm_lon_204.53_lat_19.82_pres_0.5826.fits')
	_,ind     = np.unique(data['Wave/freq'],return_index=True)
	tck_tel   = interpolate.splrep(data['Wave/freq'][ind],data['Total'][ind], k=2, s=0)
	tel_vis = interpolate.splev(sim.x,tck_tel,der=0,ext=1)

	fig, ax = plt.subplots(1,1, figsize=(15,4),facecolor='black')
	ax.set_facecolor('black')
	ax.plot(sim.x[1000001:],tel_nir[1000001:],'gray',lw=0.5)
	ax.plot(sim.x[0:1000001],tel_vis[0:1000001],'gray',lw=0.5)
	ax.set_ylim(-2,2)
	ax.set_xlim(380,2650)

	# plot filters
	for band in ['R','y','J','H','K']:
		filt_i = Bandpass.load(sim.filter_path, sim.zp_file, band)
		ax.plot(filt_i.xraw,filt_i.yraw*.5,'darkgray',lw=0.8)

	return fig, ax


def get_order_value(x,y,order_filename):
    """
    Given the order centers and free spectral ranges tabulated in
    order_filename, return the peak and mean of y (e.g. SNR) within (a
    padded window around) each order.

    inputs:
    -------
    x - array
        wavelength array [nm] corresponding to y

    y - array
        quantity to summarize per order (e.g. SNR), evaluated at x

    order_filename - str
        path to order bounds file (wavelength [nm], order width [nm],
        comma delimited) passed to instrument.get_order_bounds

    returns:
    --------
    order_cen_lam - array
        center wavelength [nm] of each order, from order_filename

    snr_peaks - array
        maximum value of y within +/-1.3*(fsr/2) of each order center

    snr_means - array
        mean value of y within +/-1.3*(fsr/2) of each order center
    """
    order_cen_lam,fsr = get_order_bounds(order_filename)

    snr_peaks = []
    snr_means = []
    for i,lam_cen in enumerate(order_cen_lam):
        sub_snr = y[np.where((x > (lam_cen - 1.3*fsr[i]/2)) & (x < (lam_cen+1.3*fsr[i]/2)))[0]]
        snr_peaks.append(np.nanmax(sub_snr))
        snr_means.append(np.nanmean(sub_snr))

    return np.array(order_cen_lam), np.array(snr_peaks), np.array(snr_means)


##############################################################
# The same figures as methods on Simulate
###############################################################

class SimulatePlotsMixin:
    """
    The figures above, as methods on Simulate, with the scene filled in.

    Each returns the matplotlib (fig, ax) so it can be adjusted afterwards,
    and writes a file only when given a savepath. Methods that need observed
    data call observe() first, so they work on a freshly built scene -- the
    exposure is cached, so that costs nothing once it has run.

    Kept deliberately thin: these pick objects off self and forward. Anything
    with real plotting logic in it belongs in a function above, which stays
    usable on its own for domain objects that never came from a Simulate.

    Each method is named after the function it calls, which looks like
    recursion and is not: a method body does not see the class namespace, so
    the bare `plot_snr(...)` inside `def plot_snr(self, ...)` resolves to the
    module-level function.
    """

    # ---- throughput and coupling: available as soon as the scene is built ----

    def plot_coupling(self, savepath=None, bands=YJHK):
        "Fiber coupling efficiency vs wavelength, including the Strehl and PIAA terms. Returns (fig, ax)."
        return plot_coupling(self.spectrograph, savepath=savepath, bands=bands)

    def plot_base_throughput(self, savepath=None, bands=YJHK):
        "Base instrument throughput vs wavelength -- everything except fiber coupling. Returns (fig, ax)."
        return plot_base_throughput(self.spectrograph, savepath=savepath, bands=bands)

    def plot_throughput(self, savepath=None):
        "Coupling, base throughput and their product on one axis. Returns (fig, ax)."
        self.observe()  # only for the exposure time in the filename
        return plot_throughput(self.spectrograph, self.star, self.filt, self.ao_system,
                               savepath=savepath)

    def plot_tracking_bands(self, trackbands=('J', 'JHgap', 'H'), plot_telluric=True, savepath=None):
        "Candidate tracking-camera bandpasses over the stellar and telluric spectra. Returns (fig, ax)."
        return plot_tracking_bands(self.star, self.atmosphere, self.ao_system,
                                   trackbands=list(trackbands), plot_telluric=plot_telluric,
                                   savepath=savepath)

    def plot_doppler_spectrographs(self):
        "Wavelength coverage of this and other Doppler spectrographs, on the stellar spectrum. Never writes a file. Returns (fig, ax)."
        return plot_doppler_spectrographs(self)

    # ---- the exposure ----

    def plot_snr(self, snrtype='pixel', savepath=None, bands=YJHK):
        "SNR vs wavelength, per pixel or per resolution element (snrtype='res_element'). Returns (fig, ax)."
        self.observe()
        return plot_snr(self.spectrograph, self.ao_system, self.filt, self.star,
                        snrtype=snrtype, savepath=savepath, bands=bands)

    def plot_snr_orders(self, snrtype='res_element', mode='mean', savepath=None, bands=YJHK):
        "Per-echelle-order SNR, either the order mean or its peak (mode='peak'). Returns (fig, ax)."
        self.observe()
        return plot_snr_orders(self.spectrograph, self.ao_system, self.filt, self.star,
                               snrtype=snrtype, mode=mode, savepath=savepath, bands=bands)

    def plot_spec_background(self, savepath=None, bands=YJHK):
        "Instrument and sky backgrounds on the science detector vs. wavelength. Returns (fig, ax)."
        self.observe()
        return plot_spec_background(self.spectrograph, self.star, self.filt,
                                    savepath=savepath, bands=bands)

    # ---- results that are computed rather than stored ----
    #
    # These three need something Simulate produces on demand -- an RV result or
    # the tracking exposure -- so they run it themselves. Pass a precomputed
    # one to plot several views of the same result without recomputing it.

    def plot_rv_err(self, rv_result=None, telluric_cutoff=0.01, velocity_cutoff=30,
                    savepath=None, text_pos=0, tag='test'):
        "RV precision per order, with the yJ/HK totals annotated. Returns (fig, axs)."
        if rv_result is None:
            rv_result = self.rv_precision(telluric_cutoff=telluric_cutoff, velocity_cutoff=velocity_cutoff)
        return plot_rv_err(self.spectrograph, rv_result, self.atmosphere, self.star, self.filt,
                           savepath=savepath, text_pos=text_pos, tag=tag)

    def plot_telluric_mask(self, rv_result=None, telluric_cutoff=0.01, velocity_cutoff=30, savepath=None):
        "The telluric mask used by the RV calculation, over the stellar and telluric spectra. Returns (fig, ax)."
        if rv_result is None:
            rv_result = self.rv_precision(telluric_cutoff=telluric_cutoff, velocity_cutoff=velocity_cutoff)
        return plot_telluric_mask(self.spectrograph, rv_result, self.atmosphere, savepath=savepath)

    def plot_track_background(self, savepath=None, bands=YJHK):
        "Tracking-camera signal against its sky and instrument backgrounds. Raises if no tracking camera was configured. Returns (fig, axs)."
        return plot_track_background(self.star, self.tracking(), self.filt,
                                     savepath=savepath, bands=bands)
