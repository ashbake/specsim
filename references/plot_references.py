##############################################################
# Archived plots: the ones specsim no longer maintains
###############################################################
#
# Split out of specsim/plot.py, which now holds only the figures a Simulate
# can draw of its own scene. These are the leftovers, kept for reference
# rather than use, and they are NOT imported by the package -- run them by
# pointing a python session at this file directly.
#
# They fall into four groups:
#
#   Needs data the repo does not ship
#     plot_stellar_colors, plot_cool_stars, plot_brown_dwarfs,
#     load_brown_dwarfs_AB, load_confirmed_planets, plot_tracking_cam_spot_rms
#       -- population catalogs and colour curves that were never committed.
#     plot_throughput_components_HK / _YJ / plot_throughput_components
#       -- the per-subsystem throughput tree (ao/, bspec/, feicam/, ...) that
#          transmission_file replaced; they need a subsystems_path into a full
#          HISPEC/MODHIS data checkout.
#
#   Known broken
#     plot_throughput_nice -- references an undefined `ngs` (the locals are
#       ngs_bspec/ngs_rspec), so it raises NameError on every call, and reads a
#       hispec_subsystems_11032022/ path that no longer exists.
#     plot_photonic_lantern_boost -- body is `pass`.
#
#   Superseded
#     plot_rv_err_gen -- the raw-array form of plot_rv_err, from before there
#       were domain objects to pass.
#
#   Styling helpers the above use
#     get_AO_plot_scheme, setup_plot_style, _require_subsystems_path

import numpy as np
from scipy import interpolate
from scipy import signal
import matplotlib.pylab as plt
from matplotlib.ticker import MultipleLocator
from astropy.io import fits
import pandas as pd

from dataclasses import replace

from specsim.paths import DATA_DIR
from specsim.spectrograph import get_order_bounds, grid_interp_coupling, pick_coupling_rounded
from specsim.trackingcamera import get_tracking_band
from specsim.bandpass import Bandpass, YJHK
from specsim.star import Star, StarParams
from specsim.functions import *

DATAPATH = DATA_DIR
SAVEPATH = './output/'


def get_AO_plot_scheme():
	"""
	Define a fixed set of AO mode names plus matching plot styling
	(guide-star-type label, linestyle, color, linewidth) for consistent
	plotting across figures

	output
	------
	modes : list of str
		AO mode names
	modes2 : list of str
		guide star type label per mode ('NGS' or '' for LGS modes)
	linestyles : list of str
		matplotlib linestyle per mode
	colors : list of str
		matplotlib color per mode
	widths : list of float
		matplotlib linewidth per mode
	"""
	modes    = ['100JH','80J','80H','100K','SH','LGS_100H_130','LGS_100J_130','LGS_100J_45','LGS_STRAP_130','LGS_STRAP_45']
	modes2   = ['NGS', 'NGS', 'NGS','NGS','NGS','','','','','']
	linestyles = ['-','-','-','-','-','--','--','--','-.','-.']
	colors   = ['m','b','orange','gray','g','r','c','b','gray','black']
	widths   = [1, 1.5,  1,    1, 1.5,2, 1.5,1.5,  1, 1]

	return modes, modes2, linestyles, colors, widths


# instrument project plots


def setup_plot_style():
	"""
	Set global matplotlib rcParams used by the plotting functions in
	this module (font size 14, sans-serif font family, axes line width
	1.3). Intended to be called once before making plots to give them a
	consistent style.

	Parameters
	----------
	None

	Returns
	-------
	None
		Does not return anything and does not save or draw a figure;
		only mutates global matplotlib.rcParams / plt.rcParams state.
	"""
	import matplotlib
	font = {'size'   : 14}
	matplotlib.rc('font', **font)
	plt.rcParams['font.size'] = '14'
	plt.rcParams['font.family'] = 'sans'
	plt.rcParams['axes.linewidth'] = '1.3'
	fontname = 'DIN Condensed'#'Arial Narrow'


def plot_rv_err_gen(v,s,order_cens,rv_order,rv_floor=0.3,savefig=True,tag='test',annotate=False):
	"""
	Generic (non-`so`-based) version of plot_rv_err: plot SNR/pixel and
	per-order RV precision vs. wavelength from raw arrays, useful for
	comparing RV precision across spectrograph designs without needing
	a full storage_object instance.

	Top panel: spectrum s vs. wavelength v, redrawn once per order
	center in order_cens, each colored by its normalized wavelength
	position (Spectral_r colormap).
	Bottom panel: rv_order [m/s] vs. order_cens [nm], with a dashed
	line at rv_floor, gray shading over the 1450-2400nm and 980-1330nm
	bands, and (if annotate=True) text annotations giving the combined
	yJ-band and HK-band RV precision (quadrature sum of the per-order
	values with rv_floor).

	Parameters
	----------
	v : array
		wavelength array [nm] plotted in the top (SNR) panel
	s : array
		spectrum/SNR array plotted against v in the top panel
	order_cens : array
		center wavelength [nm] of each spectrograph order; used as the
		x-axis in the bottom (RV precision) panel and to color the top
		panel traces
	rv_order : array
		RV precision [m/s] per order, plotted against order_cens in the
		bottom panel
	rv_floor : float
		systematic RV noise floor [m/s] plotted as a dashed reference
		line and combined in quadrature with rv_order when annotate is
		True (default 0.3)
	savefig : bool
		if True, save the figure to disk (default True)
	tag : str
		label used as the top panel title and in the saved filename
		(default 'test')
	annotate : bool
		if True, add text annotations of the combined yJ-band and
		HK-band RV precision to the bottom panel (default False)

	Returns
	-------
	fig, axs : matplotlib Figure and array of Axes
		the created figure and its two subplots. If savefig is True, the
		figure is also written to './RV_precision_<tag>.png'
	"""
	col_table = plt.get_cmap('Spectral_r')
	fig, axs = plt.subplots(2,figsize=(7,7),sharex=True)
	plt.subplots_adjust(bottom=0.15,hspace=0.1,left=0.15,right=0.85,top=0.85)

	axs[1].plot([950,2400],[rv_floor,rv_floor],'k--',lw=0.7)
	axs[1].fill_between([1450,2400],0,1e10,facecolor='gray',alpha=0.2)
	axs[1].fill_between([980,1330],0,1e10,facecolor='gray',alpha=0.2)
	axs[1].grid('True')
	axs[1].set_ylim(-0,3*np.median(rv_order))
	axs[1].set_xlim(950,2400)
	axs[1].set_ylabel(r'$\sigma_{RV}$ [m/s]')
	axs[1].set_xlabel('Wavelength [nm]')
	axs[0].set_ylabel('SNR/pixel')
	axs[0].set_title(tag)

	axs[0].grid('True')
	for i,lam_cen in enumerate(order_cens):
		wvl_norm = (lam_cen - 900.) / (2500. - 900.)
		axs[0].plot(v,s,zorder=200,color=col_table(wvl_norm))
		axs[1].plot(lam_cen,rv_order[i],'o',zorder=100,color=col_table(wvl_norm),markeredgecolor='k')
	
	if annotate:
		sub_yj = rv_order[np.where((rv_order!=np.inf) & (order_cens < 1400))[0]]
		sub_hk = rv_order[np.where((rv_order!=np.inf) & (order_cens > 1400))[0]]
		dv_yj = 1. / (np.nansum(1./sub_yj**2.))**0.5	# 
		dv_hk = 1. / (np.nansum(1./sub_hk**2.))**0.5	# 
		dv_yj_tot = (rv_floor**2 +dv_yj**2.)**0.5	# 
		dv_hk_tot = (rv_floor**2 +dv_hk**2.)**0.5	# # 
		# 2*np.median(so.obs.rv_order)
		axs[1].text(1050,0.5,r'$\sigma_{yJ}$=%sm/s'%round(dv_yj_tot,1),fontsize=12,zorder=101)
		axs[1].text(1500,0.5,r'$\sigma_{HK}$=%sm/s'%round(dv_hk_tot,1),fontsize=12,zorder=101)
	if savefig:
		plt.savefig('./RV_precision_%s.png'%tag)

	return fig,axs


def load_brown_dwarfs_AB(sheet_file=DATAPATH + 'populations/ucd_sheet_teff.xlsx'):
    """
    Load Adam Burgasser's brown dwarf compilation spreadsheet
    ('ucd_sheet_teff.xlsx') and pull out H magnitude and effective
    temperature columns for use as a brown dwarf population sample
    (e.g. for overplotting on H mag vs. Teff figures).

    Not a plotting function; it only reads the spreadsheet. The file is not
    shipped with the repo -- pass sheet_file to point at your own copy.

    Parameters
    ----------
    sheet_file : str
        path to the .xlsx compilation (default
        DATAPATH+'populations/ucd_sheet_teff.xlsx')

    Returns
    -------
    hmag : ndarray
        2MASS H-band magnitudes ('H_2MASS' column)
    teff : ndarray
        effective temperatures ('teff' column) [K]
    """
    xl = pd.ExcelFile(sheet_file)
    #xl.sheet_names
    first_sheet = xl.sheet_names[0]
    df = xl.parse(first_sheet)
    #df.head()
    teff = df['teff']
    hmag = df['H_2MASS']

    return  hmag.values,teff.values



# STAND ALONE PLOTTING FUNCTIONS


def load_confirmed_planets(planets_filename=DATAPATH + 'populations/confirmed_planets_PS_2023.01.12_16.07.07.csv'):
    """
    Load host star H magnitudes and effective temperatures from a
    confirmed planets catalog (NASA Exoplanet Archive format)

    input
    -----
    planets_filename - str
        path to confirmed planets csv file

    output
    ------
    hmags - array
        host star H magnitudes
    teffs - array
        host star effective temperatures [K]
    """
    planet_data =  pd.read_csv(planets_filename,delimiter=',',comment='#')
    hmags = planet_data['sy_hmag']
    teffs = planet_data['st_teff']
    return hmags,teffs


def plot_stellar_colors():
	"""
	Plot stellar color-vs-band curves relative to H band for a set of
	stellar temperatures, to compare how much brighter/fainter each
	photometric band is relative to H across spectral types.

	Reads DATAPATH+'WFE/HAKA/color_curves.csv' (tab-delimited, one
	column per stellar temperature plus a 'Temp' column of band names)
	and, for each temperature column (excluding 'Temp', '2500', and
	'3800'), plots (band - H) vs. band index, with a text label of the
	temperature (in K) placed at the first band.

	Parameters
	----------
	None

	Returns
	-------
	None
		Does not return anything. Saves the figure to
		SAVEPATH+'stellar_colors_H.png'.
	"""
	f = pd.read_csv(DATAPATH + 'WFE/HAKA/color_curves.csv',delimiter='\t')
	
	plt.figure()
	bands = f['Temp'].values
	for key in f.keys():
		if key=='Temp':continue
		if key=='2500':continue
		if key=='3800':continue
		p = plt.plot(bands,f[key]- f[key][6],label=key)
		plt.text(0, f[key][0]- f[key][6] ,key+'K', c=p[0].get_color())
	
	#plt.legend(fontsize=12)
	plt.xlim(-1,len(bands))
	plt.xlabel('Band')
	plt.ylabel('Band - H')
	plt.ylim(18,-2)
	plt.subplots_adjust(bottom=0.15,left=0.15)
	plt.grid()
	plt.savefig(SAVEPATH + 'stellar_colors_H.png')


def plot_cool_stars():
	"""
	Scatter plot of host star effective temperature vs. H magnitude
	for confirmed planets around cool (Teff < 4000K), small (Rp < 2 Rearth),
	short period (Teq < 360K) stars
	"""
	planets_filename = DATAPATH + 'populations/rv_less2earthrad_less360Teq_less4000Teff_planets_.csv'
	planet_data =  pd.read_csv(planets_filename, delimiter=',', comment='#')

	hmags = planet_data['sy_hmag']
	teffs = planet_data['st_teff']
	mass = planet_data['pl_bmassj']
	teq  = planet_data['pl_eqt']
	names = planet_data['pl_name']
	hostnames = planet_data['hostname']
	rvamps = planet_data['pl_rvamp']

	plt.figure()
	plt.scatter(teffs,hmags)


def plot_brown_dwarfs():
	"""
	Plot a brown dwarf population sample from the UltracoolSheet
	compilation, to look at the H-magnitude distribution and the
	relationship between H magnitude and estimated effective
	temperature for late M through T dwarfs.

	Reads './data/populations/UltracoolSheetMain.csv' and derives an
	approximate Teff [K] for each object from its infrared spectral
	type (spt_ir, M6-T6) via a fixed spectral-type-to-Teff lookup table;
	objects outside M6-T6 (or with non-string spectral type) get Teff=0.
	Produces two separate figures:
	1. Histogram of H magnitude (H_MKO column, 100 bins).
	2. Scatter plot of H magnitude vs. derived Teff [K].

	Parameters
	----------
	None

	Returns
	-------
	None
		Does not return anything and does not call plt.savefig; the two
		figures are left open on the current pyplot state for the caller
		to save or display.
	"""
	bd_filename = DATAPATH + 'populations/UltracoolSheetMain.csv'
	bd_data =  pd.read_csv(bd_filename,delimiter=',',comment='#')

	#sp_type = bd_data['spt_opt']
	sp_type = bd_data['spt_ir']
	hmags = bd_data['H_MKO']
	#jmags = bd_data['J_2MASS']
	jmags = bd_data['J_MKO']
	W1    = bd_data['W1']
	W2    = bd_data['W2']
	sp  =[]
	for x in sp_type.values:
		if type(x)==str: 
			sp.append(x[0:2])
		else:
			sp.append(0)

	teffs = np.zeros_like(sp_type,dtype=float)
	teffs[np.where(sp_type.values=='M6')[0]] = 2600
	teffs[np.where(sp_type.values=='M7')[0]] = 2400
	teffs[np.where(sp_type.values=='M8')[0]] = 2200
	teffs[np.where(sp_type.values=='M9')[0]] = 2100
	teffs[np.where(sp_type.values=='L0')[0]] = 2000
	teffs[np.where(sp_type.values=='L1')[0]] = 1950
	teffs[np.where(sp_type.values=='L2')[0]] = 1900
	teffs[np.where(sp_type.values=='L3')[0]] = 1850
	teffs[np.where(sp_type.values=='L4')[0]] = 1800
	teffs[np.where(sp_type.values=='L5')[0]] = 1750
	teffs[np.where(sp_type.values=='L6')[0]] = 1700
	teffs[np.where(sp_type.values=='L7')[0]] = 1600
	teffs[np.where(sp_type.values=='L8')[0]] = 1500
	teffs[np.where(sp_type.values=='T1')[0]] = 1300
	teffs[np.where(sp_type.values=='T2')[0]] = 1200
	teffs[np.where(sp_type.values=='T3')[0]] = 1100
	teffs[np.where(sp_type.values=='T4')[0]] = 1000
	teffs[np.where(sp_type.values=='T5')[0]] = 900
	teffs[np.where(sp_type.values=='T6')[0]] = 800

	plt.figure()
	plt.hist(hmags,bins=100,alpha=0.7)

	plt.figure()
	plt.plot(hmags,teffs,'o',alpha=0.8)
	plt.xlabel('H Mag')
	plt.ylabel('T$_{eff}$ (K)')
	plt.subplots_adjust(left=0.15)


def plot_tracking_cam_spot_rms(camera='h2rg',aberrations_file=DATAPATH + 'instrument/hispec/track/HISPEC_ParaxialTel_OAP_TrackCamParax_SpotSizevsField.txt'):
	"""
	Plot tracking camera optical spot size (RMS diameter, in pixels) vs.
	field radius, to check how spot blur grows toward the edge of the
	tracking camera field of view at different wavelengths.

	Reads a spot-size vs. field text file (default the HISPEC copy under
	DATAPATH+'instrument/hispec/track/', the same file the tracking camera's
	aberrations_file points at) containing
	field angle [deg] and RMS spot size [um] at several wavelengths, and
	plots RMS spot diameter (converted to pixels via a fixed 18um pixel
	pitch and a sqrt(2) diagonal-cut factor) vs. field radius [arcsec]
	for the total RMS, 900nm, and 2200nm cases.

	Parameters
	----------
	camera : str
		name of the tracking camera; accepted but currently unused in
		the function body (the pixel pitch is hardcoded to 18um instead
		of being looked up for this camera) (default 'h2rg')
	aberrations_file : str
		path to the ZEMAX spot-size vs. field text file (default the HISPEC
		copy under DATAPATH+'instrument/hispec/track/')

	Returns
	-------
	None
		Does not return anything. Saves the figure to
		SAVEPATH+'tracking_cam_spot_RMS.png'.
	"""
	f = np.loadtxt(aberrations_file)
	field, rmstot, rms900,rms1000,rms1200,rms1400,rms1600,rms2200  = f.T #field [deg], rms [um]
	#_,pixel_pitch,_,_ = select_tracking_cam(camera=camera)
	pixel_pitch=18
	plt.figure()
	# multiply rms by sqrt (2) to get a diagonal cut, multiple by 2 to get diameter
	plt.plot(field*3600,np.sqrt(2) * 2*rmstot/pixel_pitch,label='total') 
	plt.plot(field*3600,np.sqrt(2) * 2*rms900/pixel_pitch,label='900nm')
	plt.plot(field*3600,np.sqrt(2) * 2*rms2200/pixel_pitch,label='2200nm')
	plt.xlabel('Field Radius [arcsec]')
	plt.ylabel('RMS Diameter [pix]')
	plt.title('Tracking Camera Spot RMS')
	plt.legend()

	plt.savefig(SAVEPATH + 'tracking_cam_spot_RMS.png')


def plot_photonic_lantern_boost(sim):
	"""
	Not implemented. Placeholder for a planned plot of the SNR/coupling
	boost from using a photonic lantern (spectrograph.pl_on), presumably
	comparing performance with and without the photonic lantern in the
	blue channel.

	Parameters
	----------
	sim : specsim.simulate.Simulate
		an already-built scene (unused; function body is only `pass`).
		Would presumably use sim.spectrograph.pl_on and re-run
		sim.observe()/sim.rv_precision() with pl_on toggled once implemented.

	Returns
	-------
	None
		Function body is currently just `pass`; it does no computation,
		draws nothing, and saves nothing.
	"""
	pass


if __name__=='__main__':
	print('Loaded Plot Tools')


########## THROUGHPUT PLOTS (moved here from throughput_tools.py) 


def plot_throughput_nice(telluric_file,datapath=DATAPATH + 'throughput/hispec_subsystems_11032022/',outputdir='../output/'):
    """
    Plot the HISPEC yJ-band end-to-end throughput for the MRI proposal,
    comparing NGS (natural guide star) vs. LGS (laser guide star) AO
    mode throughput curves across the blue and red spectrograph arms.

    Note: telluric_file and outputdir are both overwritten internally
    with hardcoded values, so the values passed in are not used.

    Loads precomputed throughput text files ('ngs_throughput_bspec.txt',
    'lgs_throughput_bspec.txt', 'ngs_throughput_HK.txt',
    'lgs_throughput_HK.txt') from outputdir and plots throughput vs.
    wavelength [microns] for NGS (seagreen) and LGS (gray) mode, split
    at 1.333 microns into blue-arm and red-arm segments. Y-axis is
    'End-to-End Throughput' (limited to 0.005-0.075), with the
    1.33-1.49 micron gap whited out and the yJ order-gap/edge bands
    shaded gray. Custom log-spaced y-ticks and rotated x-ticks are set.

    Parameters
    ----------
    telluric_file : str
        path to a telluric transmission FITS file; accepted but unused,
        as the function immediately reassigns it to a hardcoded path
    datapath : str
        directory containing per-subsystem throughput files; accepted
        but not referenced in the function body (default
        DATAPATH + 'throughput/hispec_subsystems_11032022/')
    outputdir : str
        directory to read the precomputed *_throughput_*.txt files
        from; accepted but immediately overwritten to './output/'
        inside the function (default '../output/')

    Returns
    -------
    None
        Does not return anything. The plt.savefig calls that would
        write to outputdir+'e2e_mri_plot_yJ.png'/'.pdf' are currently
        commented out, so the figure is left open rather than saved.
    """
    # plot red only
    telluric_file = DATAPATH + 'telluric/psg_out_2020.08.02_l0_800nm_l1_2700nm_res_0.001nm_lon_204.53_lat_19.82_pres_0.5826.fits'
    outputdir     = './output/'
    w, ngs_bspec = np.loadtxt(outputdir + 'ngs_throughput_bspec.txt').T
    w, lgs_bspec = np.loadtxt(outputdir + 'lgs_throughput_bspec.txt').T
    w, ngs_rspec = np.loadtxt(outputdir + 'ngs_throughput_HK.txt').T
    w, lgs_rspec = np.loadtxt(outputdir + 'lgs_throughput_HK.txt').T

    plt.figure(figsize=(10,5))
    ib = np.where(w < 1.333)[0]
    ir = np.where(w > 1.333)[0]
    #cen_lam, snr_peaks,snr_means = get_order_value(so,w*1000,ngs_bspec)
    plt.plot(w[ib],ngs_bspec[ib],c='seagreen',linewidth=1)
    plt.plot(w[ir],ngs_bspec[ir],c='seagreen',linewidth=1)
    
    plt.plot(w[ib],lgs_bspec[ib],c='gray',linewidth=1)
    plt.plot(w[ir],lgs_rspec[ir],c='gray',linewidth=1)
    
    plt.xlabel('Wavelength (microns)',color='k')
    plt.ylabel('End-to-End Throughput',color='k')
    plt.ylim(0.005,0.075)
    #plt.xlim(0.980, 1.490)
    plt.axhline(np.max(ngs),c='k',linestyle='--',linewidth=2)
    plt.fill_between([1.33, 1.49],0.00,y2=1,facecolor='w',zorder=110)
    plt.fill_between([0.98, 1.07],0.0,y2=1,facecolor='gray',alpha=0.2,zorder=-110)
    plt.fill_between([1.170,1.327],0.0,y2=1,facecolor='gray',alpha=0.2,zorder=-110)
    plt.fill_between([1.490,1.780],0.0,y2=1,facecolor='gray',alpha=0.2,zorder=110)
    plt.fill_between([1.990,2.460],0.0,y2=1,facecolor='gray',alpha=0.2,zorder=110)

    #plt.title("HISPEC E2E Except Coupling")
    # y lines
    yticks = [0.01, 0.03, 0.05, 0.1, 0.2, 0.4, 0.8]
    #yticks = [0.01, 0.03, 0.09, 0.27, 0.81]
    xticks = np.round((np.arange(0.98, 1.49,0.04)),2)
    plt.yticks(ticks=yticks,labels=yticks,color='k',fontsize=12)
    plt.xticks(rotation=90,ticks=xticks,labels=xticks,color='k',fontsize=12)
    plt.grid(axis='y',alpha=0.4)
    plt.subplots_adjust(bottom=0.17)
    plt.title('HISPEC yJ Throughput')
    #plt.savefig(outputdir + 'e2e_mri_plot_yJ.png')
    #plt.savefig(outputdir + 'e2e_mri_plot_yJ.pdf')


# REQUIRES OBSERVATION/AO/FILT/STAR/INSTRUMENT INSTANCES


def _require_subsystems_path(subsystems_path, caller):
    """
    The budget plots below are the only thing left that wants a throughput
    curve per subsystem. The spectrograph reads one pre-summed base-throughput
    file now, so that tree is no longer bundled with specsim and there is no
    sensible default to fall back on -- say where it went instead of failing
    on a path nobody set.
    """
    if subsystems_path is None:
        raise ValueError(
            "%s needs subsystems_path: the folder holding one '<subsystem>/<subsystem>_throughput.csv' "
            "per subsystem (tel, ao, feicom, feired, fibred, rspec, feiblue, fibblue, bspec). specsim no "
            "longer ships that tree -- the spectrograph reads a single pre-summed curve from "
            "transmission_file -- so point this at the throughput folder of a full HISPEC/MODHIS data "
            "checkout, e.g. '<HISPEC>/_data/throughput/hispec_subsystems/'." % caller)
    return subsystems_path


def plot_throughput_components_HK(telluric_file=DATAPATH + 'telluric/psg_out_2020.08.02_l0_800nm_l1_2700nm_res_0.001nm_lon_204.53_lat_19.82_pres_0.5826.fits',
                                    subsystems_path = None,
                                    coupling_path = DATAPATH + 'instrument/hispec/throughput/coupling/',
                                    outputdir=SAVEPATH,
                                    ngs_wfe=[130,3],
                                    lgs_wfe=[220,9.4],
                                    atm=1,adc=1):
    """
    Build and plot the cumulative (red-path, H+K band) system throughput
    for the MRI proposal figure: telluric atmosphere, telescope, Keck AO,
    front-end injection (FEI) optics, fiber coupling (NGS and LGS cases via
    pick_coupling_rounded), and spectrograph, each curve layered
    cumulatively on a log-scale plot. Saves the figure as PNG and PDF; does
    not return anything.

    inputs
    ------
    telluric_file : string, optional
        path to a FITS file (PSG telluric transmission model) with
        'Wave/freq' and 'Total' columns, used for the atmospheric
        transmission curve
    subsystems_path : string
        required -- path to the directory of per-subsystem
        '<subsystem>/<subsystem>_throughput.csv' files. Not bundled with
        specsim, which reads one pre-summed base-throughput curve instead;
        point this at a full HISPEC/MODHIS data checkout
    coupling_path : string, optional
        path to the coupling grid directory passed to pick_coupling_rounded
    outputdir : string, optional
        directory to save the output 'e2e_plot_HK.png'/'.pdf' figures.
        Default SAVEPATH
    ngs_wfe : list of 2 floats, optional [nm, mas]
        [high-order WFE (ho_wfe), dynamic tip-tilt (tt_dynamic)] for the
        natural-guide-star AO case, passed to pick_coupling_rounded.
        Default [130,3]
    lgs_wfe : list of 2 floats, optional [nm, mas]
        [high-order WFE (ho_wfe), dynamic tip-tilt (tt_dynamic)] for the
        laser-guide-star AO case, passed to pick_coupling_rounded.
        Default [220,9.4]
    atm : int, optional
        0 or 1, whether atmosphere was included in the coupling simulation
        grid selected by pick_coupling_rounded. Default 1
    adc : int, optional
        0 or 1, whether the ADC was included in the coupling simulation grid
        selected by pick_coupling_rounded. Default 1

    outputs
    -------
    None
        Draws a new matplotlib figure and saves it to
        '<outputdir>/e2e_plot_HK.png' and '<outputdir>/e2e_plot_HK.pdf'
    """
    subsystems_path = _require_subsystems_path(subsystems_path, 'plot_throughput_components_HK')
    data={}
    data['red'] = {}

    colors = ['b','orange','gray','yellow','lightblue','green','k']
    labels = ['Atmosphere','Telescope','Keck AO','FEI','Fiber \nCoupling','Fiber\nPropogation',]
    for spec in ['red']:
        if spec=='red':
            include = ['tel', 'ao', 'feicom', 'feired','fibred','rspec']#,'coupling']
        if spec=='blue':
            include = ['tel', 'ao', 'feicom', 'feiblue','fibblue','bspec']#,'coupling']

        for i in include:
            if i==include[0]:
                w,s = np.loadtxt(subsystems_path + i + '/%s_throughput.csv'%i, delimiter=',',skiprows=1).T
                data[spec][i] = s
            else:
                wtemp, stemp = np.loadtxt(subsystems_path + i + '/%s_throughput.csv'%i, delimiter=',',skiprows=1).T
                # interpolate onto s
                f = interpolate.interp1d(wtemp, stemp, bounds_error=False,fill_value=0)
                data[spec][i] = f(w)
                #plt.plot(w,s,label=i)

    #load atmosphere and degrade to lower res, resample onto w
    teldata      = fits.getdata(telluric_file)
    _,ind  = np.unique(teldata['Wave/freq'],return_index=True)
    tck_tel   = interpolate.splrep(teldata['Wave/freq'][ind],teldata['Total'][ind], k=2, s=0)
    telluric  = interpolate.splev(1000*w,tck_tel,der=0,ext=1)
    telluric_spec  = degrade_spec(w,telluric,1000)
    data['atm'] = telluric_spec
 
    #load coupling for two options
    # inputs : waves,dynwfe,ttStatic,ttDynamic
    data['coupling_NGS'],strehl  = pick_coupling_rounded(coupling_path,w,ngs_wfe[0], ngs_wfe[1])
    data['coupling_LGS'],strehl2 = pick_coupling_rounded(coupling_path,w,lgs_wfe[0], lgs_wfe[1])


    if np.max(w)>1000: w/=1000
    # plot red only
    spec = 'red'
    plt.figure(figsize=(7,6))
    plt.semilogy(w,data['atm'],c='royalblue',linewidth=1)
    plt.plot(w,data['atm']*data[spec]['tel'],c='darkorange',linewidth=1)
    plt.plot(w,data['atm']* data[spec]['tel'] * data[spec]['ao'],c='silver',linewidth=1)
    plt.plot(w, data['atm']*data[spec]['tel'] * data[spec]['ao']* \
                    data[spec]['feicom']*data[spec]['feired'],c='gold',linewidth=1)
    
    plt.plot(w,data['atm']*data[spec]['tel'] * data[spec]['ao']* \
                    data[spec]['feicom']*data[spec]['feired']*data[spec]['fibred']*\
                    data['coupling_NGS'],c='steelblue',alpha=0.8,linewidth=1)
    
    ngs =  data[spec]['tel'] * data[spec]['ao']* \
                    data[spec]['feicom']*data[spec]['feired']*data[spec]['fibred']*\
                    data[spec]['rspec']*data['coupling_NGS']
    lgs =  data[spec]['tel'] * data[spec]['ao']* \
                    data[spec]['feicom']*data[spec]['feired']*data[spec]['fibred']*\
                    data[spec]['rspec']*data['coupling_LGS']
    #np.savetxt(outputdir + 'ngs_throughput_HK.txt',np.vstack((w,ngs)).T)
    #np.savetxt(outputdir + 'lgs_throughput_HK.txt',np.vstack((w,lgs)).T)

    ngs[np.where(ngs<0.015)[0]] = np.nan
    lgs[np.where((ngs<0.015) & (w > 1.9))[0]] = np.nan
    lgs[np.where(lgs<0.01)[0]] = np.nan
    lgs[np.where((lgs<0.015) & (w > 1.9))[0]] = np.nan
    plt.plot(w,data['atm']*ngs,c='seagreen',linewidth=1)
    
    plt.plot(w,data['atm']*lgs,c='seagreen',alpha=0.5,linewidth=1)
    
    plt.xlabel('Wavelength (microns)',color='k')
    plt.ylabel('Cumulative Throughput (log)',color='k')
    plt.ylim(0.01,1)
    plt.xlim(1.490, 2.455)
    plt.axhline(np.max(ngs),c='k',linestyle='--',linewidth=2)
    plt.fill_between([1.810, 1.960],0.01,y2=1,facecolor='w',zorder=110)
    plt.fill_between([1.490,1.780],0.01,y2=1,facecolor='gray',alpha=0.2,zorder=110)
    plt.fill_between([1.990,2.460],0.01,y2=1,facecolor='gray',alpha=0.2,zorder=110)

    #plt.title("HISPEC E2E Except Coupling")
    # y lines
    #yticks = [0.01, 0.03, 0.05, 0.1, 0.2, 0.4, 0.8]
    yticks = [0.01, 0.03, 0.09, 0.27, 0.81]
    xticks = np.round((np.arange(1.49, 2.45,0.04)),2)
    plt.yticks(ticks=yticks,labels=yticks,color='k',fontsize=12)
    plt.xticks(rotation=90,ticks=xticks,labels=xticks,color='k',fontsize=12)
    plt.grid(axis='y',alpha=0.4)
    plt.subplots_adjust(bottom=0.17)
    plt.title('HK Throughput')
    plt.savefig(outputdir + 'e2e_plot_HK.png')
    plt.savefig(outputdir + 'e2e_plot_HK.pdf')


def plot_throughput_components_YJ(telluric_file=DATAPATH + 'telluric/psg_out_2020.08.02_l0_800nm_l1_2700nm_res_0.001nm_lon_204.53_lat_19.82_pres_0.5826.fits',
                                    subsystems_path = None,
                                    coupling_path = DATAPATH + 'instrument/hispec/throughput/coupling/',
                                    outputdir=SAVEPATH,
                                    ngs_wfe=[130,3],
                                    lgs_wfe=[220,9.4],
                                    atm=1,adc=1):
    """
    Build and plot the cumulative (blue-path, y+J band) system throughput
    for the MRI proposal figure: telescope, Keck AO, front-end injection
    (FEI) optics, fiber coupling (NGS and LGS cases, computed with
    photonic lantern on via grid_interp_coupling/pick_coupling_rounded with
    lo_wfe=50, defocus=30), and spectrograph, layered cumulatively on a
    log-scale plot. Also saves the NGS/LGS cumulative throughput arrays to
    text files. Saves the figure as PNG and PDF; does not return anything.

    inputs
    ------
    telluric_file : string, optional
        path to a FITS file (PSG telluric transmission model) with
        'Wave/freq' and 'Total' columns; loaded and degraded but not
        plotted in this function (see semilogy line, currently commented
        out)
    subsystems_path : string
        required -- path to the directory of per-subsystem
        '<subsystem>/<subsystem>_throughput.csv' files. Not bundled with
        specsim, which reads one pre-summed base-throughput curve instead;
        point this at a full HISPEC/MODHIS data checkout
    coupling_path : string, optional
        coupling grid directory for grid_interp_coupling and pick_coupling_rounded
    outputdir : string, optional
        directory to save the output 'e2e_mri_plot_yJ.png'/'.pdf' figures
        and the 'ngs_throughput_bspec.txt'/'lgs_throughput_bspec.txt' data
        files. Default SAVEPATH
    ngs_wfe : list of 2 floats, optional [nm, mas]
        [high-order WFE (ho_wfe), dynamic tip-tilt (tt_dynamic)] for the
        natural-guide-star AO case, passed to pick_coupling_rounded.
        Default [130,3]
    lgs_wfe : list of 2 floats, optional [nm, mas]
        [high-order WFE (ho_wfe), dynamic tip-tilt (tt_dynamic)] for the
        laser-guide-star AO case, passed to pick_coupling_rounded.
        Default [220,9.4]
    atm : int, optional
        0 or 1, whether atmosphere was included in the coupling simulation
        grid selected by grid_interp_coupling/pick_coupling_rounded.
        Default 1
    adc : int, optional
        0 or 1, whether the ADC was included in the coupling simulation
        grid selected by grid_interp_coupling/pick_coupling_rounded.
        Default 1

    outputs
    -------
    None
        Draws a new matplotlib figure and saves it to
        '<outputdir>/e2e_mri_plot_yJ.png' and
        '<outputdir>/e2e_mri_plot_yJ.pdf'; also writes
        '<outputdir>/ngs_throughput_bspec.txt' and
        '<outputdir>/lgs_throughput_bspec.txt'
    """
    subsystems_path = _require_subsystems_path(subsystems_path, 'plot_throughput_components_YJ')
    data={}
    data['red'] = {}
    data['blue'] =  {}

    #data['Atmosphere'] = pass

    colors = ['b','orange','gray','yellow','lightblue','green','k']
    labels = ['Atmosphere','Telescope','Keck AO','FEI','Fiber \nCoupling','Fiber\nPropogation',]
    for spec in ['red','blue']:
        if spec=='red':
            include = ['tel', 'ao', 'feicom', 'feired','fibred','rspec']#,'coupling']
        if spec=='blue':
            include = ['tel', 'ao', 'feicom', 'feiblue','fibblue','bspec']#,'coupling']

        for i in include:
            if i==include[0]:
                w,s = np.loadtxt(subsystems_path + i + '/%s_throughput.csv'%i, delimiter=',',skiprows=1).T
                data[spec][i] = s
            else:
                wtemp, stemp = np.loadtxt(subsystems_path + i + '/%s_throughput.csv'%i, delimiter=',',skiprows=1).T
                # interpolate onto s
                f = interpolate.interp1d(wtemp, stemp, bounds_error=False,fill_value=0)
                data[spec][i] = f(w)
                #plt.plot(w,s,label=i)

    #load atmosphere and degrade to lower res, resample onto w
    teldata      = fits.getdata(telluric_file)
    _,ind  = np.unique(teldata['Wave/freq'],return_index=True)
    tck_tel   = interpolate.splrep(teldata['Wave/freq'][ind],teldata['Total'][ind], k=2, s=0)
    telluric = interpolate.splev(1000*w,tck_tel,der=0,ext=1)
    telluric_spec  = degrade_spec(w,telluric,100)
    data['atm'] = telluric_spec
 
    #load coupling for two options
    # inputs : waves,dynwfe,ttStatic,ttDynamic
    out = grid_interp_coupling(1,path=coupling_path,atm=atm,adc=adc)
    #data['coupling_NGS'],strehl  = pick_coupling(w,ngs_wfe[0],0,ngs_wfe[1],LO=0,PLon=1,points=out[0],values=out[1:])
    data['coupling_NGS'],strehl = pick_coupling_rounded(coupling_path,w,ngs_wfe[0], ngs_wfe[1], lo_wfe=50, tt_static=0, defocus=30, atm=1,adc=1,pl_on=1,piaa_boost=1.3)
    out = grid_interp_coupling(1,path=coupling_path,atm=atm,adc=adc)
    #data['coupling_LGS'],strehl2 = pick_coupling(w,lgs_wfe[0],0,lgs_wfe[1],LO=30,PLon=1,points=out[0],values=out[1:])
    data['coupling_LGS'],strehl2  = pick_coupling_rounded(coupling_path,w,lgs_wfe[0], lgs_wfe[1], lo_wfe=50, tt_static=0, defocus=30, atm=1,adc=1,pl_on=1,piaa_boost=1.3)

    if np.max(w)>1000: w/=1000
    # plot blue only
    spec = 'blue'
    plt.figure(figsize=(7,6))
    #plt.semilogy(w,data['atm'],c='royalblue',linewidth=1)
    plt.plot(w,data[spec]['tel'],c='darkorange',linewidth=1)
    plt.plot(w, data[spec]['tel'] * data[spec]['ao'],c='silver',linewidth=1)
    plt.plot(w,data[spec]['tel'] * data[spec]['ao']* \
                    data[spec]['feicom']*data[spec]['feiblue'],c='gold',linewidth=1)
    
    plt.plot(w, data[spec]['tel'] * data[spec]['ao']* \
                    data[spec]['feicom']*data[spec]['feiblue']*data[spec]['fibblue']*\
                    data['coupling_NGS'],c='steelblue',alpha=0.8,linewidth=1)
    
    ngs =  data[spec]['tel'] * data[spec]['ao']* \
                    data[spec]['feicom']*data[spec]['feiblue']*data[spec]['fibblue']*\
                    data[spec]['bspec']*data['coupling_NGS']
    lgs = data[spec]['tel'] * data[spec]['ao']* \
                    data[spec]['feicom']*data[spec]['feiblue']*data[spec]['fibblue']*\
                    data[spec]['bspec']*data['coupling_LGS']
    
    np.savetxt(outputdir + 'ngs_throughput_bspec.txt',np.vstack((w,ngs)).T)
    np.savetxt(outputdir+'lgs_throughput_bspec.txt',np.vstack((w,lgs)).T)

    ngs[np.where(ngs<0.015)[0]] = np.nan
    lgs[np.where((ngs<0.015) & (w > 1.9))[0]] = np.nan
    lgs[np.where(lgs<0.005)[0]] = np.nan
    lgs[np.where((lgs<0.005) & (w > 1.9))[0]] = np.nan
    plt.plot(w,ngs,c='seagreen',linewidth=1)
    
    plt.plot(w,lgs,c='seagreen',alpha=0.5,linewidth=1)
    
    plt.xlabel('Wavelength (microns)',color='k')
    plt.ylabel('Cumulative Throughput (log)',color='k')
    plt.ylim(0.005,1)
    plt.xlim(0.980, 1.490)
    plt.axhline(np.max(ngs),c='k',linestyle='--',linewidth=2)
    plt.fill_between([1.33, 1.49],0.00,y2=1,facecolor='w',zorder=110)
    plt.fill_between([0.98, 1.07],0.0,y2=1,facecolor='gray',alpha=0.2,zorder=-110)
    plt.fill_between([1.170,1.327],0.0,y2=1,facecolor='gray',alpha=0.2,zorder=-110)
    
    #plt.title("HISPEC E2E Except Coupling")
    # y lines
    yticks = [0.01, 0.03, 0.05, 0.1, 0.2, 0.4, 0.8]
    #yticks = [0.01, 0.03, 0.09, 0.27, 0.81]
    xticks = np.round((np.arange(0.98, 1.49,0.04)),2)
    #plt.yticks(ticks=yticks,labels=yticks,color='k',fontsize=12)
    plt.xticks(rotation=90,ticks=xticks,labels=xticks,color='k',fontsize=12)
    plt.grid(axis='y',alpha=0.4)
    plt.subplots_adjust(bottom=0.17)
    plt.title('yJ Throughput')
    plt.savefig(outputdir + 'e2e_mri_plot_yJ.png')
    plt.savefig(outputdir + 'e2e_mri_plot_yJ.pdf')


def plot_throughput_components(telluric_file=DATAPATH + 'telluric/psg_out_2020.08.02_l0_800nm_l1_2700nm_res_0.001nm_lon_204.53_lat_19.82_pres_0.5826.fits',
                                    subsystems_path = None,
                                    coupling_path = DATAPATH + 'instrument/hispec/throughput/coupling/',
                                    outputdir=SAVEPATH,
                                    ngs_wfe=[130,3],
                                    lgs_wfe=[220,9.4],
                                    atm=1,adc=1):
    """
    Build and plot the cumulative system throughput across both the blue
    (y+J) and red (H+K) paths on a single figure: telescope, Keck AO,
    front-end injection (FEI) optics, fiber coupling (NGS and LGS, photonic
    lantern off, via grid_interp_coupling/pick_coupling_rounded with
    lo_wfe=50, defocus=30), fiber propagation, and spectrograph, layered
    cumulatively with labeled annotations. Also saves the per-band NGS/LGS
    cumulative throughput arrays to text files, and saves the figure as PNG
    and PDF.

    inputs
    ------
    telluric_file : string, optional
        path to a FITS file (PSG telluric transmission model) with
        'Wave/freq' and 'Total' columns, loaded/degraded into data['atm']
        (not directly plotted in this function)
    subsystems_path : string
        required -- path to the directory of per-subsystem
        '<subsystem>/<subsystem>_throughput.csv' files. Not bundled with
        specsim, which reads one pre-summed base-throughput curve instead;
        point this at a full HISPEC/MODHIS data checkout
    coupling_path : string, optional
        coupling grid directory for grid_interp_coupling and pick_coupling_rounded
    outputdir : string, optional
        directory to save the output 'e2e_plot_all.png'/'.pdf' figures and
        the 'ngs_throughput_<band>.txt'/'lgs_throughput_<band>.txt' data
        files (band = 'blue' or 'red'). Default SAVEPATH
    ngs_wfe : list of 2 floats, optional [nm, mas]
        [high-order WFE (ho_wfe), dynamic tip-tilt (tt_dynamic)] for the
        natural-guide-star AO case, passed to pick_coupling_rounded.
        Default [130,3]
    lgs_wfe : list of 2 floats, optional [nm, mas]
        [high-order WFE (ho_wfe), dynamic tip-tilt (tt_dynamic)] for the
        laser-guide-star AO case, passed to pick_coupling_rounded.
        Default [220,9.4]
    atm : int, optional
        0 or 1, whether atmosphere was included in the coupling simulation
        grid selected by grid_interp_coupling/pick_coupling_rounded.
        Default 1
    adc : int, optional
        0 or 1, whether the ADC was included in the coupling simulation
        grid selected by grid_interp_coupling/pick_coupling_rounded.
        Default 1

    outputs
    -------
    allw : list of arrays
        wavelength array (microns) used for each band, in the loop order
        ['blue','red']
    allngs : list of arrays
        cumulative NGS throughput (with low values set to NaN for plot
        clarity) for each band, in the loop order ['blue','red']
    alllgs : list of arrays
        cumulative LGS throughput (with low values set to NaN for plot
        clarity) for each band, in the loop order ['blue','red']
    data : dict
        nested dict of intermediate per-surface throughput curves and
        coupling arrays used to build the plot (keys 'red', 'blue', 'atm',
        'coupling_NGS', 'coupling_LGS')

    Side effects
    ------------
    Draws a new matplotlib figure and saves it to
    '<outputdir>/e2e_plot_all.png' and '<outputdir>/e2e_plot_all.pdf'; also
    writes '<outputdir>/ngs_throughput_<band>.txt' and
    '<outputdir>/lgs_throughput_<band>.txt' for band in ['blue','red']
    """
    subsystems_path = _require_subsystems_path(subsystems_path, 'plot_throughput_components')
    data={}
    data['red'] = {}
    data['blue'] =  {}

    colors = ['b','orange','gray','yellow','lightblue','green','k']
    labels = ['Atmosphere','Telescope','Keck AO','FEI','Fiber \nCoupling','Fiber\nPropogation',]
    for spec in ['red','blue']:
        if spec=='red':
            include = ['tel', 'ao', 'feicom', 'feired','fibred','rspec']#,'coupling']
        if spec=='blue':
            include = ['tel', 'ao', 'feicom', 'feiblue','fibblue','bspec']#,'coupling']

        for i in include:
            if i==include[0]:
                w,s = np.loadtxt(subsystems_path + i + '/%s_throughput.csv'%i, delimiter=',',skiprows=1).T
                data[spec][i] = s
            else:
                wtemp, stemp = np.loadtxt(subsystems_path + i + '/%s_throughput.csv'%i, delimiter=',',skiprows=1).T
                # interpolate onto s
                f = interpolate.interp1d(wtemp, stemp, bounds_error=False,fill_value=0)
                data[spec][i] = f(w)
                #plt.plot(w,s,label=i)

    #load atmosphere and degrade to lower res, resample onto w
    teldata      = fits.getdata(telluric_file)
    _,ind  = np.unique(teldata['Wave/freq'],return_index=True)
    tck_tel   = interpolate.splrep(teldata['Wave/freq'][ind],teldata['Total'][ind], k=2, s=0)
    telluric  = interpolate.splev(1000*w,tck_tel,der=0,ext=1)
    telluric_spec  = degrade_spec(w,telluric,100)
    data['atm']    = telluric_spec
 
    #load coupling for two options
    # inputs : waves,dynwfe,ttStatic,ttDynamic
    out = grid_interp_coupling(1,path=coupling_path,atm=atm,adc=adc)
    data['coupling_NGS'],strehl = pick_coupling_rounded(coupling_path,w,ngs_wfe[0], ngs_wfe[1], lo_wfe=50, tt_static=0, defocus=30, atm=atm,adc=adc,pl_on=0,piaa_boost=1.3)
 
    out = grid_interp_coupling(1,path=coupling_path,atm=atm,adc=adc)
    data['coupling_LGS'],strehl2  = pick_coupling_rounded(coupling_path,w,lgs_wfe[0], lgs_wfe[1], lo_wfe=50, tt_static=0, defocus=30, atm=atm,adc=adc,pl_on=0,piaa_boost=1.3)

    if np.max(w)>1000: w/=1000
    lw=2
    # save ngs,lgs total
    allw,allngs,alllgs = [],[],[]
    # plot red only
    fig, ax = plt.subplots(1,figsize=(9,6))
    colors = ['blue','red','yellow','purple','green','cyan']
    for spec in ['blue','red']:
        if spec=='red':
            include = ['tel', 'ao', 'feicom', 'feired', 'fibred','rspec']#,'coupling']
        if spec=='blue':
            include = ['tel', 'ao', 'feicom', 'feiblue','fibblue','bspec']#,'coupling']

        #plt.semilogy(w,data['atm'],c='royalblue',linewidth=1)
        # telescope
        ax.plot(w,data[spec]['tel'],c='darkorange',linewidth=lw)
        #nfiraos ao
        ax.plot(w, data[spec]['tel'] * data[spec]['ao'],c='gray',linewidth=lw)
        #fei
        ax.plot(w, data[spec]['tel'] * data[spec]['ao']* \
                        data[spec]['feicom']*data[spec][include[3]],c='gold',linewidth=lw)
        #coupling
        ax.plot(w,data[spec]['tel'] * data[spec]['ao']* \
                        data[spec]['feicom']*data[spec][include[3]]*data['coupling_NGS'],\
                        c='steelblue',alpha=0.8,linewidth=lw)
        #fibers
        ax.plot(w,data[spec]['tel'] * data[spec]['ao']* \
                        data[spec]['feicom']*data[spec][include[3]]*data[spec][include[4]]*\
                        data['coupling_NGS'],c='purple',alpha=0.8,linewidth=lw)
        
        ngs =  data[spec]['tel'] * data[spec]['ao']* \
                        data[spec]['feicom']*data[spec][include[3]]*data[spec][include[4]]*\
                        data[spec][include[5]]*data['coupling_NGS']
        lgs =  data[spec]['tel'] * data[spec]['ao']* \
                        data[spec]['feicom']*data[spec][include[3]]*data[spec][include[4]]*\
                        data[spec][include[5]]*data['coupling_LGS']
        np.savetxt(outputdir + 'ngs_throughput_%s.txt'%spec,np.vstack((w,ngs)).T)
        np.savetxt(outputdir + 'lgs_throughput_%s.txt'%spec,np.vstack((w,lgs)).T)

        ngs[np.where(ngs<0.015)[0]] = np.nan
        lgs[np.where((ngs<0.015) & (w > 1.9))[0]] = np.nan
        lgs[np.where(lgs<0.01)[0]] = np.nan
        lgs[np.where((lgs<0.015) & (w > 1.9))[0]] = np.nan
        #spec
        ax.plot(w,ngs,c='seagreen',linewidth=lw)
        allngs.append(ngs)
        allw.append(w)
        alllgs.append(lgs)
        #plt.plot(w,lgs,c='seagreen',alpha=0.5,linewidth=lw)
    
    ax.set_ylim(0.01,1)
    ax.set_xlim(0.985, 2.455)
    ax.axhline(np.max(ngs),c='k',linestyle='--',linewidth=2)
    ax.fill_between([1.327, 1.5],0.01,y2=1,facecolor='w',zorder=110)
    ax.fill_between([1.490,1.780],0.01,y2=1,facecolor='gray',alpha=0.2,zorder=110)
    ax.fill_between([1.990,2.460],0.01,y2=1,facecolor='gray',alpha=0.2,zorder=110)
    ax.fill_between([0.98, 1.07],0.0,y2=1,facecolor='gray',alpha=0.2,zorder=-110)
    ax.fill_between([1.170,1.327],0.0,y2=1,facecolor='gray',alpha=0.2,zorder=-110)

    # add text to plot
    ax.text(1.34,0.89,'Telescope',zorder=200,fontsize=10)
    ax.text(1.34,0.74,'NFIRAOS',zorder=200,fontsize=10)
    ax.text(1.34,0.45,'FEI Optics',zorder=200,fontsize=10)
    ax.text(1.34,0.27,'Coupling',zorder=200,fontsize=10)
    ax.text(1.34,0.23,'Fibers',zorder=200,fontsize=10)
    ax.text(1.34,0.09,'SPEC',zorder=200,fontsize=10)


    #plt.title("HISPEC E2E Except Coupling")
    # y lines
    yticks = [0.01, 0.03, 0.05, 0.1, 0.2, 0.4, 0.8]
    #yticks = [0.01, 0.03, 0.09, 0.27, 0.81]
    xticks = np.round((np.arange(1.49, 2.45,0.04)),2)
    #plt.yticks(ticks=yticks,labels=yticks,color='k',fontsize=12)
    #plt.xticks(rotation=90,ticks=xticks,labels=xticks,color='k',fontsize=12)
    ax.yaxis.grid(True, which='both',alpha=0.5)
    ax.yaxis.set_minor_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    plt.subplots_adjust(bottom=0.17)
    ax.set_title('Cumulative Throughput')
    ax.set_xlabel('Wavelength (microns)',color='k')
    ax.set_ylabel('Throughput',color='k')
    plt.savefig(outputdir + 'e2e_plot_all.png')
    plt.savefig(outputdir + 'e2e_plot_all.pdf')
    return allw,allngs,alllgs,data


##############################################################
# Helpers moved here from obs_tools.py (only used by plots)
###############################################################
