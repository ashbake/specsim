##############################################################
# Star: owns a star's parameters plus the spectrum derived from them
###############################################################
#
# Replaces the orchestration that used to live in the old
# source_tools.load_stellar_model(x, mag, teff, vsini, so, rv), which took
# a `so` storage object and reached into so.filt/so.stel itself. Here the
# Filter dependency is passed explicitly to load(), and the derived state
# (loaded spectrum, scale factor, which model grid was used) lives on the
# instance instead of being unpacked into so.stel.* by the caller.
#
# The model-grid readers (load_phoenix, load_sonora) stay module-level
# functions below -- they're pure file IO and are useful without a Star.
# calc_nphot/scale_stellar are methods, since both read the star's own
# magnitude (and, for scale_stellar, its loaded vraw/sraw) and take the
# bandpass as an argument, exactly like magnitude_in_band. The rotation
# kernel is a pure math helper with no star state, so it lives in
# functions.py as lsf_rotate() alongside define_lsf(). All of these used
# to live in source_tools.py, which no longer exists. The filter-side
# helpers (load_filter/get_zp module-level, family_for_band on Bandpass)
# live in bandpass.py.

import os
from dataclasses import dataclass, replace
from typing import Optional, Literal

import numpy as np
from scipy import interpolate
from astropy.io import fits
from astropy.convolution import convolve

from specsim.bandpass import Bandpass
from specsim.functions import SPEEDOFLIGHT, integrate, lsf_rotate

PHOT_PER_S_M2_PER_JY = 1.51e7  # http://astroweb.case.edu/ssm/ASTR620/mags.html
WAV_MARGIN_NM = 5  # nm; buffer added past a filter's exact bounds when picking a
                    # model-grid load range, since load_phoenix/load_sonora clip
                    # with a strict inequality and never return a point exactly
                    # at the requested wav_start/wav_end


def load_phoenix(stelname,stelpath,wav_start=750,wav_end=780):
    """
    Load a PHOENIX stellar spectrum fits file and return the requested
    wavelength subarray, converted to photon flux units.

    http://phoenix.astro.physik.uni-goettingen.de/?page_id=15

    Converts flux from ergs/s/cm2/cm to phot/cm2/s/nm using
    https://hea-www.harvard.edu/~pgreen/figs/Conversions.pdf
    then to phot/m2/s/nm.

    inputs:
    -------
    stelname - str
        filename of the PHOENIX spectrum fits file (flux only; the
        wavelength grid is loaded separately from
        'WAVE_PHOENIX-ACES-AGSS-COND-2011.fits' in stelpath)

    stelpath - str
        directory path containing stelname and the PHOENIX wavelength file

    wav_start - float
        lower wavelength bound of the returned subarray [nm] (default 750)

    wav_end - float
        upper wavelength bound of the returned subarray [nm] (default 780)

    returns:
    --------
    wavelength - array
        wavelength subarray [nm]

    flux - array
        photon flux subarray [phot/m2/s/nm]
    """
    # conversion factor

    f = fits.open(stelpath + stelname)
    spec = f[0].data / (1e8) # ergs/s/cm2/cm to ergs/s/cm2/Angstrom for conversion
    f.close()
    
    wave_file = os.path.join(stelpath + 'WAVE_PHOENIX-ACES-AGSS-COND-2011.fits') #assume wave in same folder
    f = fits.open(wave_file)
    lam = f[0].data # angstroms
    f.close()
    
    # Convert
    conversion_factor = 5.03*10**7 * lam #lam in angstrom here
    spec *= conversion_factor # phot/cm2/s/angstrom
    
    # Take subarray requested
    isub = np.where((lam > wav_start*10.0) & (lam < wav_end*10.0))[0]

    # Convert 
    return lam[isub]/10.0,spec[isub] * 10 * 100**2 #nm, phot/m2/s/nm


def load_sonora(stelname,wav_start=750,wav_end=780):
    """
    Load a Sonora stellar/substellar atmosphere model file and return the
    requested wavelength subarray, converted to photon flux units.

    The file's wavelength column is loaded in microns, high to low, and is
    reversed and converted to Angstroms internally. Flux is converted from
    erg/cm2/s/Hz to erg/cm2/s/Angstrom (via c/lambda^2) and then to
    phot/cm2/s/Angstrom using
    https://hea-www.harvard.edu/~pgreen/figs/Conversions.pdf, before being
    returned as phot/m2/s/nm.

    inputs:
    -------
    stelname - str
        path to the Sonora model file (whitespace-delimited, 2 header rows,
        columns: wavelength [micron], flux [erg/cm2/s/Hz])

    wav_start - float
        lower wavelength bound of the returned subarray [nm] (default 750)

    wav_end - float
        upper wavelength bound of the returned subarray [nm] (default 780)

    returns:
    --------
    wavelength - array
        wavelength subarray [nm]

    flux - array
        photon flux subarray [phot/m2/s/nm]
    """
    f = np.loadtxt(stelname,skiprows=2)

    lam  = 10000* f[:,0][::-1] #microns to angstroms, needed for conversiosn
    spec = f[:,1][::-1] # erg/cm2/s/Hz
    
    spec *= 3e18/(lam**2)# convert spec to erg/cm2/s/angstrom
    
    conversion_factor = 5.03*10**7 * lam #lam in angstrom here
    spec *= conversion_factor # phot/cm2/s/angstrom
    
    isub = np.where( (lam > wav_start*10.0) & (lam < wav_end*10.0))[0]

    return lam[isub]/10.0,spec[isub] * 10 * 100**2 #nm, phot/m2/s/nm (my fave)


def load_diamondback(stelname, wav_start=750, wav_end=780):
    """
    Load a Sonora Diamondback (Morley et al. 2024) spectrum and return the
    requested wavelength subarray in photon flux units.

    Diamondback files differ from Bobcat (load_sonora) in two ways that
    matter here:
      - flux is F_lambda in W/m2/m (Bobcat is F_nu in erg/cm2/s/Hz), so the
        c/lambda^2 conversion used in load_sonora must NOT be applied;
      - the header length is not fixed, so non-numeric lines are skipped.

    inputs:
    -------
    stelname - str
        path to the Diamondback spectrum (columns: wavelength [micron],
        flux [W/m2/m])
    wav_start, wav_end - float
        bounds of the returned subarray [nm]

    returns:
    --------
    wavelength - array [nm], ascending
    flux - array [phot/m2/s/nm]
    """
    rows = []
    with open(stelname) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue  # header / comment line
    f = np.array(rows)
    order = np.argsort(f[:, 0])
    lam_nm = f[order, 0] * 1e3   # micron -> nm
    flam = f[order, 1]           # W/m2/m

    h = 6.62607015e-34
    c = 2.99792458e8
    phot = flam * (lam_nm * 1e-9) / (h * c) * 1e-9  # W/m2/m -> phot/s/m2/nm

    isub = np.where((lam_nm > wav_start) & (lam_nm < wav_end))[0]

    return lam_nm[isub], phot[isub]


# Sonora Bobcat surface-gravity grid [m/s^2], as written in its filenames
# (sp_t<teff>g<g>nc_m0.0). Evenly spaced in log g.
SONORA_G_GRID = np.array([10, 17, 31, 56, 100, 178, 316, 562, 1000, 1780, 3160])


def _infer_model_from_file(spec_file):
    "Bobcat files are named sp_t..., PHOENIX lte..., Diamondback t...g...f..."
    base = os.path.basename(spec_file)
    if base.startswith('lte'):
        return 'phoenix'
    if base.startswith('sp_'):
        return 'sonora'
    return 'diamondback'


@dataclass
class StarParams:
    "User-facing inputs for a single star's spectrum (on-axis star, companion, or AO reference star all use this)."
    teff: float = 3600          # K
    mag: float = 10             # mag, in the Filter's bandpass passed to load()
    vsini: float = 0            # km/s
    rv: float = 0                # km/s, used to Doppler-shift the spectrum (e.g. to offset from tellurics)
    logg: float = 4.5            # cgs; picks the PHOENIX file, and the nearest Sonora Bobcat gravity for teff < 2300
    Av: float = 0                # mag, V-band interstellar extinction applied to the model spectrum (CCM89, Rv=3.1); 0 leaves it untouched
    phoenix_folder: Optional[str] = None   # required if teff >= 2300
    sonora_folder: Optional[str] = None    # required if teff < 2300
    diam_mas: float = 0.0        # angular diameter [mas]; only used for the VFN geometric leakage term
    spec_file: Optional[str] = None  # explicit model spectrum to load instead of picking one by teff/logg
                                     # (full path for Sonora/Diamondback; filename inside phoenix_folder for PHOENIX)
    spec_model: Optional[Literal['phoenix', 'sonora', 'diamondback']] = None  # format of spec_file; inferred from its name if None


class Star:
    """
    A star's spectrum: model selection (PHOENIX/Sonora), magnitude scaling,
    rotational broadening, and RV shift, plus the resulting arrays.
    """

    def __init__(self, params: Optional[StarParams] = None, **overrides):
        """
        Build a star from its parameters. Three equivalent forms, so nothing
        has to go through StarParams unless it's already holding one:

            Star(teff=2700, mag=10, phoenix_folder=...)   # straight from keywords
            Star(sim.star.params, teff=2700)              # like that star, but hotter
            Star(some_star_params)                        # from a record you already have

        The second form is the one worth knowing: it copies everything from an
        existing star -- including the model folders, which are easy to forget
        and fail late -- and overrides only what's named.

        inputs
        ------
        params : StarParams, optional
            an existing parameter record to start from; defaults are used if
            omitted
        **overrides
            any StarParams field (teff, mag, vsini, rv, logg, Av,
            phoenix_folder, sonora_folder), applied on top of `params`
        """
        if params is None:
            params = StarParams(**overrides)
        elif overrides:
            params = replace(params, **overrides)
        self.params = params

        # derived state, set by load()
        self.v: Optional[np.ndarray] = None            # wavelength grid the spectrum is interpolated onto [nm]
        self.s: Optional[np.ndarray] = None             # scaled/broadened/shifted spectrum [phot/s/m2/nm]
        self.vraw: Optional[np.ndarray] = None           # raw model wavelength grid [nm]
        self.sraw: Optional[np.ndarray] = None           # raw model flux [phot/m2/s/nm]
        self.model: Optional[Literal['phoenix', 'sonora', 'diamondback']] = None
        self.stel_file: Optional[str] = None
        self.factor_0: Optional[float] = None            # scale factor applied to sraw to match params.mag in filt

    def load(self, x: np.ndarray, filt: Bandpass, rv: Optional[float] = None) -> "Star":
        """
        Load the model grid, redden it by Av, scale to this star's magnitude
        in `filt`, rotationally broaden by vsini, apply an rv Doppler shift,
        and interpolate the result onto x. Extinction comes first, so
        params.mag is the observed magnitude of the reddened star -- see
        _read_grid(). Mirrors
        the old source_tools.load_stellar_model(x, mag, teff, vsini, so, rv), with
        `filt` -- a Bandpass (see specsim.bandpass), or anything duck-typed
        the same way, e.g. so.filt -- passed explicitly instead of reached
        into via `so`.

        Returns self, so calls can be chained: Star(params).load(x, filt).
        """
        p = self.params
        rv = p.rv if rv is None else rv

        l0 = min(np.min(x), np.min(filt.xraw) - WAV_MARGIN_NM)
        l1 = max(np.max(x), np.max(filt.xraw) + WAV_MARGIN_NM)

        self._load_model_grid(p.teff, p.logg, l0, l1)
        self.factor_0 = self.scale_stellar(filt, p.mag)

        tck_stel = interpolate.splrep(self.vraw, self.sraw, k=2, s=0)
        s = self.factor_0 * interpolate.splev(x, tck_stel, der=0, ext=1)

        if p.vsini > 0:
            s = self._broaden(x, s, p.vsini)

        if rv != 0:
            s = self._doppler_shift(x, s, rv)

        s[s < 0] = 0  # interpolation artifacts
        self.v, self.s = x, s
        return self

    def rescaled(self, mag: float, filt: Optional[Bandpass] = None) -> "Star":
        """
        Return a new Star reusing this star's already-loaded model grid
        (no reload of the PHOENIX/Sonora file, unless `filt` is given and
        its bandpass isn't already covered by the loaded grid), rescaled
        to a different magnitude. No .v/.s are set on the result -- only
        vraw/sraw/model/stel_file/factor_0, which is all
        magnitude_in_band() needs. Used for an AO reference star assumed
        to share the on-axis star's Teff but not necessarily its
        magnitude or the band that magnitude is quoted in.

        If `filt` is None, `mag` is assumed to be in the same band this
        star's factor_0 was already scaled to, and the rescale is a plain
        ratio: factor_0 * 10**(0.4*(old_mag - new_mag)).

        If `filt` is given (a different bandpass than the original
        scaling), factor_0 is instead recomputed via the new star's
        scale_stellar(filt, mag) -- real synthetic photometry in the new
        band -- reloading the model grid first (over the union of the old
        range and filt's range) if filt's wavelength range isn't already
        covered.
        """
        if self.factor_0 is None:
            raise RuntimeError("call load() before rescaled()")
        new_star = Star(self.params, mag=mag)
        new_star.model, new_star.stel_file = self.model, self.stel_file

        if filt is None:
            new_star.vraw, new_star.sraw = self.vraw, self.sraw
            new_star.factor_0 = self.factor_0 * 10 ** (0.4 * (self.params.mag - mag))
            return new_star

        vraw, sraw = self.vraw, self.sraw
        if (np.min(filt.xraw) < np.min(vraw)) or (np.max(filt.xraw) > np.max(vraw)):
            wav_start = min(np.min(filt.xraw), np.min(vraw)) - WAV_MARGIN_NM
            wav_end = max(np.max(filt.xraw), np.max(vraw)) + WAV_MARGIN_NM
            vraw, sraw = new_star._read_grid(wav_start, wav_end)

        new_star.vraw, new_star.sraw = vraw, sraw
        new_star.factor_0 = new_star.scale_stellar(filt, mag)
        return new_star

    def magnitude_in_band(self, bandpass: Bandpass) -> float:
        """
        Apparent magnitude of this (already-loaded) star in a different
        photometric filter band, given as a Bandpass (see
        specsim.bandpass). Mirrors the old source_tools.get_band_mag, reading
        vraw/sraw/model/stel_file/factor_0 off self instead of needing them
        passed in explicitly alongside a `so`.
        """
        if self.factor_0 is None:
            raise RuntimeError("call load() (or rescaled()) before magnitude_in_band()")

        filt_interp = bandpass.interp()

        vraw, sraw = self.vraw, self.sraw
        if (np.min(bandpass.xraw) < np.min(vraw)) or (np.max(bandpass.xraw) > np.max(vraw)):
            wav_start = np.min(bandpass.xraw) - WAV_MARGIN_NM
            wav_end = np.max(bandpass.xraw) + WAV_MARGIN_NM
            vraw, sraw = self._read_grid(wav_start, wav_end)

        filtered = self.factor_0 * sraw * filt_interp(vraw)
        flux = integrate(vraw, filtered)
        flux_Jy = flux / PHOT_PER_S_M2_PER_JY / bandpass.dl_l

        return -2.5 * np.log10(flux_Jy / bandpass.zp)

    def calc_nphot(self, bandpass: Bandpass, mag: Optional[float] = None) -> float:
        """
        Photon flux [phot/s/m2] this star would deliver at the top of Earth's
        atmosphere through `bandpass`, from its magnitude alone (no model
        spectrum involved). The exact inverse of magnitude_in_band(), and
        shaped the same way: the bandpass supplies dl_l/zp, the star supplies
        the magnitude.

        http://astroweb.case.edu/ssm/ASTR620/mags.html -- see the table there
        for dl_l/zp values for some standard bands.

        inputs:
        -------
        bandpass - Bandpass
            a specsim.bandpass.Bandpass (or anything duck-typed the same
            way); supplies dl_l (delta lambda over lambda, unitless) and zp
            (flux at m=0 in Jansky)

        mag - float, optional
            magnitude in bandpass. Defaults to this star's params.mag, which
            is what the scaling path wants; pass it explicitly to ask what a
            different magnitude would deliver through the same bandpass.

        outputs:
        --------
        photon flux: float, photons per second per square meter [phot/s/m2]
        at the top of Earth's atmosphere
        """
        mag = self.params.mag if mag is None else mag

        return bandpass.dl_l * bandpass.zp * 10 ** (-0.4 * mag) * PHOT_PER_S_M2_PER_JY

    def scale_stellar(self, filt: Bandpass, mag: Optional[float] = None) -> float:
        """
        Compute the scale factor needed to normalize this star's loaded model
        spectrum (vraw/sraw) so that its integrated flux through `filt`
        matches a given magnitude.

        Interpolates the filter transmission onto the stellar wavelength grid,
        integrates the filtered stellar spectrum, and compares it to the
        expected photon flux for the requested magnitude (via calc_nphot) to
        derive a single multiplicative scale factor. Raises a Warning if the
        stellar model does not fully cover the filter bandpass.

        inputs:
        -------
        filt - Bandpass
            a specsim.bandpass.Bandpass (or anything duck-typed the same way);
            must provide xraw/yraw (filter wavelength [nm] and transmission)
            as well as dl_l and zp attributes used by calc_nphot

        mag - float, optional
            desired magnitude of the star in the filter bandpass. Defaults to
            this star's params.mag.

        returns:
        --------
        factor - float
            multiplicative scale factor to apply to sraw so that its
            integrated flux through the filter matches mag
        """
        if self.vraw is None:
            raise RuntimeError("no model grid loaded -- call load() first")
        mag = self.params.mag if mag is None else mag

        if (np.min(filt.xraw) < np.min(self.vraw)) or (np.max(filt.xraw) > np.max(self.vraw)):
            raise Warning('Check that stellar model in scale_stellar extends past filter profile')

        filtered_stellar   = self.sraw * filt.interp()(self.vraw)   # filter profile resampled to phoenix times phoenix flux density
        nphot_expected_0   = self.calc_nphot(filt, mag)              # what's the integrated flux supposed to be in photons/m2/s?
        nphot_model        = integrate(self.vraw, filtered_stellar)  # what's the integrated flux now? in same units as ^

        return nphot_expected_0/nphot_model

    def _load_model_grid(self, teff, logg, wav_start, wav_end):
        """
        Pick the model file and set vraw/sraw/model/stel_file. An explicit
        params.spec_file wins (the caller chose the grid point, e.g. Bobcat
        vs Diamondback); otherwise Sonora Bobcat for teff < 2300K, at the
        grid gravity nearest logg, and PHOENIX above.
        """
        if self.params.spec_file is not None:
            self.stel_file = self.params.spec_file
            self.model = self.params.spec_model or _infer_model_from_file(self.stel_file)
            if self.model == 'phoenix' and self.params.phoenix_folder is None:
                raise ValueError("spec_file %s is a PHOENIX file, so phoenix_folder must be set too" % self.stel_file)
            self.vraw, self.sraw = self._read_grid(wav_start, wav_end)
            return

        # Both branches build a filename by concatenation, so an unset folder
        # surfaced as a bare "unsupported operand type(s) for +: 'NoneType' and
        # 'str'" that named neither the parameter nor the model. Say which one.
        model, folder = ('sonora', self.params.sonora_folder) if teff < 2300 else ('phoenix', self.params.phoenix_folder)
        if folder is None:
            raise ValueError(
                "teff=%s needs a %s model grid, but %s_folder is not set on this star's StarParams. "
                "Pass it explicitly -- StarParams(%s_folder=...) or sim.set_star(%s_folder=...) -- or take "
                "it from an existing star with sim.star.params.%s_folder. Configs set it under 'stel:' in "
                "the instrument YAML." % (teff, model.upper() if model == 'phoenix' else 'Sonora',
                                          model, model, model, model))
        if teff < 2300:
            # nearest grid gravity in log g (the grid is evenly spaced in log, so nearest
            # in linear g would be biased low); g is mks, so log g(cgs) = log10(g) + 2.
            # The default logg=4.5 gives g=316, the file used before logg was honoured here.
            g = SONORA_G_GRID[np.argmin(np.abs(np.log10(SONORA_G_GRID) + 2 - logg))]
            self.stel_file = self.params.sonora_folder + 'sp_t%sg%snc_m0.0' % (int(teff), int(g))
            self.model = 'sonora'
        else:
            teff_str = str(int(teff)).zfill(5)
            logg_str = '{:.2f}'.format(logg)
            self.stel_file = 'lte%s-%s-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits' % (teff_str, logg_str)
            self.model = 'phoenix'
        self.vraw, self.sraw = self._read_grid(wav_start, wav_end)

    def _read_grid(self, wav_start, wav_end):
        """
        Read this star's already-chosen model file (self.model/self.stel_file)
        over a wavelength range, reddened by params.Av.

        Every path that touches a model grid goes through here -- the initial
        load and the widen-the-range reloads in rescaled()/magnitude_in_band()
        -- so the extinction is applied once, to the raw model spectrum,
        before any magnitude scaling. That makes params.mag the *observed*
        (reddened) magnitude in its band, and leaves the reddening visible as
        a colour: magnitude_in_band() in another band, and hence an AO guide
        magnitude colour-converted from it, see the extincted spectrum too.
        """
        if self.model == 'sonora':
            vraw, sraw = load_sonora(self.stel_file, wav_start=wav_start, wav_end=wav_end)
        elif self.model == 'diamondback':
            vraw, sraw = load_diamondback(self.stel_file, wav_start=wav_start, wav_end=wav_end)
        else:
            vraw, sraw = load_phoenix(self.stel_file, self.params.phoenix_folder,
                                                     wav_start=wav_start, wav_end=wav_end)
        return vraw, self._extinction(vraw, sraw, self.params.Av)

    def _broaden(self, x, s, vsini):
        dwvl_mean = np.abs(np.nanmean(np.diff(x)))
        dvel_mean = (dwvl_mean / np.nanmean(x)) * SPEEDOFLIGHT / 1e3
        kernel, _ = lsf_rotate(dvel_mean, vsini, epsilon=0.6)
        return convolve(s, kernel, normalize_kernel=True)

    def _doppler_shift(self, x, s, rv):
        doppler_factor = 1.0 + (rv * 1000) / SPEEDOFLIGHT
        tck = interpolate.splrep(x * doppler_factor, s, k=3, s=0)
        return interpolate.splev(x, tck, der=0, ext=1)

    @staticmethod
    def _extinction(wave_nm, flux, Av, Rv=3.1):
        """
        Redden a spectrum by interstellar extinction, using the Cardelli, Clayton
        & Mathis (1989) A(lambda)/A_V curve.

        A pure math helper with no star state, like lsf_rotate() -- it's here
        rather than in functions.py because it works on a spectrum's own
        wavelength grid, alongside the model-grid readers above.

        inputs:
        -------
        wave_nm - float or array
            wavelength grid of `flux` [nm]

        flux - float or array
            flux (any units; the extinction is multiplicative)

        Av - float
            V-band extinction [mag]. 0 returns `flux` unchanged.

        Rv - float
            total-to-selective extinction ratio, the shape parameter of the
            curve: ~2.0 (steep, dense clouds) to ~5.5 (grey); 3.1 is the
            diffuse-ISM average (default)

        returns:
        --------
        flux * 10**(-0.4 * Av * (a + b/Rv)), same shape as `flux`
        """
        if Av == 0:
            return flux

        x = 1.0 / (np.atleast_1d(np.asarray(wave_nm, dtype=float)) / 1e3)  # inverse microns
        a = np.zeros_like(x)
        b = np.zeros_like(x)

        # --- Infrared: x <= 1.1 (lambda >= 0.909 um) ---
        # CCM89 quotes this branch down to x = 0.3, but it falls smoothly to zero
        # past that, so it doubles as the extrapolation into the thermal IR.
        ir = x <= 1.1
        if np.any(ir):
            xi = x[ir]
            a[ir] = 0.574 * xi**1.61
            b[ir] = -0.527 * xi**1.61

        # --- Optical/NIR: 1.1 < x <= 3.3 ---
        opt = (x > 1.1) & (x <= 3.3)
        if np.any(opt):
            y = x[opt] - 1.82
            a[opt] = (1 + 0.17699*y - 0.50447*y**2 - 0.02427*y**3
                    + 0.72085*y**4 + 0.01979*y**5 - 0.77530*y**6
                    + 0.32999*y**7)
            b[opt] = (1.41338*y + 2.28305*y**2 + 1.07233*y**3
                    - 5.38434*y**4 - 0.62251*y**5 + 5.30260*y**6
                    - 2.09002*y**7)

        # --- Near-UV/UV: 3.3 < x <= 8.0 ---
        # anything bluer than x = 8 is held flat at the x = 8 value rather than
        # left to blow up on an extrapolated polynomial
        uv = x > 3.3
        if np.any(uv):
            xu = np.minimum(x[uv], 8.0)
            Fa = np.zeros_like(xu)
            Fb = np.zeros_like(xu)
            far = xu >= 5.9
            if np.any(far):
                xf = xu[far] - 5.9
                Fa[far] = -0.04473*xf**2 - 0.009779*xf**3
                Fb[far] = 0.2130*xf**2 + 0.1207*xf**3
            a[uv] = 1.752 - 0.316*xu - 0.104/((xu - 4.67)**2 + 0.341) + Fa
            b[uv] = -3.090 + 1.825*xu + 1.206/((xu - 4.62)**2 + 0.263) + Fb

        a_lambda = Av * (a + b / Rv)

        return flux * 10 ** (-0.4 * a_lambda)

