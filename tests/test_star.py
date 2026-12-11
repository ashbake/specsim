"""
Tests for specsim/star.py: loading PHOENIX/Sonora model spectra, scaling
them to a target magnitude, and recovering that magnitude by integrating
the flux back through a filter bandpass (Star/Bandpass supersede the old
source_tools.load_stellar_model/get_band_mag).

These use the real model files and filter curves shipped in data/ rather
than mocks, since the whole point is to check the actual numeric pipeline
(unit conversions, integration, scaling) with real spectra.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from specsim.functions import integrate
from specsim.star import Star, StarParams, load_phoenix, load_sonora

extinction = Star._extinction

from conftest import PHOENIX_DIR, SONORA_DIR


# ---------------------------------------------------------------------------
# calc_nphot: photon flux <-> magnitude conversion
# ---------------------------------------------------------------------------

def _fake_bandpass(dl_l, zp):
    "Minimal duck-typed stand-in: calc_nphot only reads .dl_l and .zp."
    return SimpleNamespace(dl_l=dl_l, zp=zp)


def test_calc_nphot_zero_mag_matches_zeropoint_formula():
    zp = 1000.0  # Jy
    dl_l = 0.15
    nphot = Star(StarParams(mag=0)).calc_nphot(_fake_bandpass(dl_l, zp))
    expected = dl_l * zp * 1.51e7
    assert nphot == pytest.approx(expected, rel=1e-12)


def test_calc_nphot_scales_correctly_with_magnitude():
    bp = _fake_bandpass(0.2, 1500.0)
    star = Star(StarParams(mag=0))
    nphot0 = star.calc_nphot(bp, mag=0)
    nphot5 = star.calc_nphot(bp, mag=5)
    # every 5 magnitudes fainter is 100x fewer photons
    assert nphot0 / nphot5 == pytest.approx(100.0, rel=1e-8)


def test_calc_nphot_defaults_to_the_stars_own_magnitude():
    bp = _fake_bandpass(0.2, 1500.0)
    star = Star(StarParams(mag=7.5))
    assert star.calc_nphot(bp) == pytest.approx(star.calc_nphot(bp, mag=7.5), rel=1e-12)


# ---------------------------------------------------------------------------
# raw model loaders: sanity-check units/shape of what's read off disk
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("teff", [2300, 5800])
def test_load_phoenix_returns_sane_h_band_spectrum(teff):
    stel_file = f"lte{teff:05d}-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    wave, flux = load_phoenix(stel_file, PHOENIX_DIR, wav_start=1490, wav_end=1780)

    assert len(wave) > 100
    assert np.all(np.diff(wave) > 0)  # strictly increasing wavelength
    assert wave.min() >= 1490 and wave.max() <= 1780
    assert np.all(np.isfinite(flux))
    assert np.all(flux >= 0)
    assert np.median(flux) > 0


def test_load_sonora_returns_sane_h_band_spectrum():
    stel_file = SONORA_DIR + "sp_t1400g316nc_m0.0"
    wave, flux = load_sonora(stel_file, wav_start=1490, wav_end=1780)

    assert len(wave) > 10
    assert np.all(np.diff(wave) > 0)
    assert wave.min() >= 1490 and wave.max() <= 1780
    assert np.all(np.isfinite(flux))
    assert np.all(flux >= 0)
    assert np.median(flux) > 0


# ---------------------------------------------------------------------------
# Integrated-flux / magnitude round trip: scale a model to a target
# magnitude in a bandpass (Star.load), then independently integrate the
# scaled flux back through that bandpass (Star.magnitude_in_band, which
# reloads the model file itself) and check the magnitude comes back out.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "teff,band,mag",
    [
        (5800, "J", 8.0),
        (5800, "H", 10.0),
        (5800, "K", 10.0),
        (2300, "H", 12.0),  # boundary teff that should still pick phoenix
    ],
)
def test_phoenix_model_scaled_to_mag_recovers_mag_in_bandpass(make_bandpass, teff, band, mag):
    bp = make_bandpass(band)
    x = np.arange(bp.xraw.min() - 50, bp.xraw.max() + 50, 0.01)

    star = Star(StarParams(teff=teff, mag=mag, phoenix_folder=PHOENIX_DIR, sonora_folder=SONORA_DIR)).load(x, bp)
    assert star.model == "phoenix"

    recovered_mag = star.magnitude_in_band(bp)
    assert recovered_mag == pytest.approx(mag, abs=1e-6)


@pytest.mark.parametrize(
    "teff,band,mag",
    [
        (1400, "H", 14.0),
        (1400, "K", 14.0),
    ],
)
def test_sonora_model_scaled_to_mag_recovers_mag_in_bandpass(make_bandpass, teff, band, mag):
    bp = make_bandpass(band)
    x = np.arange(bp.xraw.min() - 50, bp.xraw.max() + 50, 0.01)

    star = Star(StarParams(teff=teff, mag=mag, phoenix_folder=PHOENIX_DIR, sonora_folder=SONORA_DIR)).load(x, bp)
    assert star.model == "sonora"

    recovered_mag = star.magnitude_in_band(bp)
    assert recovered_mag == pytest.approx(mag, abs=1e-6)


def test_star_magnitude_in_band_reloads_model_when_band_not_covered(make_bandpass):
    # Star.magnitude_in_band should reload the model file from disk (over
    # the requested bandpass's own wavelength range) when the star's
    # already-loaded grid doesn't fully cover it -- exercise that fallback
    # path explicitly, and check it agrees with a star loaded wide enough
    # from the start that no reload is needed.
    filt_j = make_bandpass("J")
    filt_h = make_bandpass("H")

    narrow_x = np.arange(filt_j.xraw.min() - 50, filt_j.xraw.max() + 50, 0.01)
    narrow_star = Star(StarParams(teff=5800, mag=9.0, phoenix_folder=PHOENIX_DIR, sonora_folder=SONORA_DIR)).load(narrow_x, filt_j)
    assert filt_h.xraw.max() > narrow_star.vraw.max()  # confirm H isn't covered by the loaded (J-band) grid
    mag_h_via_reload = narrow_star.magnitude_in_band(filt_h)

    wide_x = np.arange(filt_j.xraw.min() - 50, filt_h.xraw.max() + 50, 0.01)
    wide_star = Star(StarParams(teff=5800, mag=9.0, phoenix_folder=PHOENIX_DIR, sonora_folder=SONORA_DIR)).load(wide_x, filt_j)
    mag_h_no_reload = wide_star.magnitude_in_band(filt_h)

    assert mag_h_via_reload == pytest.approx(mag_h_no_reload, abs=1e-6)


def test_scale_stellar_raises_if_model_does_not_cover_filter(make_bandpass):
    bp = make_bandpass("H")
    star = Star(StarParams(mag=10))
    # model grid narrower than the filter on both sides
    star.vraw = np.linspace(bp.xraw.min() + 10, bp.xraw.max() - 10, 50)
    star.sraw = np.ones_like(star.vraw)
    with pytest.raises(Warning):
        star.scale_stellar(bp)


def test_scale_stellar_raises_if_no_model_loaded(make_bandpass):
    with pytest.raises(RuntimeError):
        Star(StarParams(mag=10)).scale_stellar(make_bandpass("H"))


# ---------------------------------------------------------------------------
# Rotational broadening should redistribute flux within the bandpass, not
# create or destroy it.
# ---------------------------------------------------------------------------

def test_vsini_broadening_conserves_band_integrated_flux(make_bandpass):
    bp = make_bandpass("H")
    x = np.arange(bp.xraw.min() - 20, bp.xraw.max() + 20, 0.005)
    mag = 10.0

    s_unbroadened = Star(StarParams(teff=5800, mag=mag, vsini=0, phoenix_folder=PHOENIX_DIR, sonora_folder=SONORA_DIR)).load(x, bp).s
    s_broadened = Star(StarParams(teff=5800, mag=mag, vsini=15, phoenix_folder=PHOENIX_DIR, sonora_folder=SONORA_DIR)).load(x, bp).s

    filt_interp = bp.interp()
    flux_unbroadened = integrate(x, s_unbroadened * filt_interp(x))
    flux_broadened = integrate(x, s_broadened * filt_interp(x))

    assert flux_broadened == pytest.approx(flux_unbroadened, rel=0.02)


# ---------------------------------------------------------------------------
# Interstellar extinction (StarParams.Av, [stel] extinction in a config).
# ---------------------------------------------------------------------------

def test_extinction_matches_ccm89_reference_values():
    wave = np.array([550.0, 1250.0, 1650.0, 2200.0])  # V, J, H, K
    a_lambda = -2.5 * np.log10(extinction(wave, np.ones(4), 1.0))
    # CCM89 with Rv=3.1: A(V)/A_V = 1 by construction, and the standard
    # near-IR ratios ~0.28/0.18/0.11 for J/H/K
    assert a_lambda[0] == pytest.approx(1.0, abs=0.01)
    assert a_lambda[1:] == pytest.approx([0.28, 0.18, 0.11], abs=0.02)
    assert np.all(np.diff(a_lambda) < 0)  # monotonically greyer to the red


def test_extinction_is_a_noop_at_av_zero():
    wave = np.linspace(900, 2500, 50)
    flux = np.linspace(1, 2, 50)
    assert extinction(wave, flux, 0) is flux


def test_av_reddens_the_star_without_changing_its_magnitude_in_its_own_band(make_bandpass):
    """
    Extinction is applied to the raw model spectrum before the magnitude
    scaling, so params.mag stays the observed magnitude in the band it is
    quoted in, and Av shows up as a colour instead.
    """
    filt_j, filt_k = make_bandpass("J"), make_bandpass("K")
    x = np.arange(filt_j.xraw.min() - 50, filt_k.xraw.max() + 50, 0.01)
    folders = dict(phoenix_folder=PHOENIX_DIR, sonora_folder=SONORA_DIR)

    clear = Star(teff=5800, mag=10.0, Av=0, **folders).load(x, filt_j)
    reddened = Star(teff=5800, mag=10.0, Av=2.0, **folders).load(x, filt_j)

    assert reddened.magnitude_in_band(filt_j) == pytest.approx(10.0, abs=1e-6)
    # J - K reddens: A_J - A_K ~ 0.17 mag per mag of A_V, so ~0.34 mag at Av=2
    reddening = ((clear.magnitude_in_band(filt_j) - clear.magnitude_in_band(filt_k))
                 - (reddened.magnitude_in_band(filt_j) - reddened.magnitude_in_band(filt_k)))
    assert reddening == pytest.approx(-0.34, abs=0.05)


def test_av_zero_leaves_the_spectrum_untouched(make_bandpass):
    bp = make_bandpass("H")
    x = np.arange(bp.xraw.min() - 20, bp.xraw.max() + 20, 0.01)
    folders = dict(phoenix_folder=PHOENIX_DIR, sonora_folder=SONORA_DIR)

    assert np.array_equal(Star(teff=5800, mag=10, **folders).load(x, bp).s,
                          Star(teff=5800, mag=10, Av=0, **folders).load(x, bp).s)


def test_missing_model_folder_names_the_parameter(make_bandpass):
    """
    StarParams defaults both model folders to None, and the filename is built
    by string concatenation, so an unset folder used to surface as a bare
    "unsupported operand type(s) for +: 'NoneType' and 'str'" naming neither
    the parameter nor the model grid it wanted.
    """
    x = np.arange(1000, 1800, 0.1)
    bp = make_bandpass("J")

    with pytest.raises(ValueError, match="phoenix_folder is not set"):
        Star(StarParams(teff=5800, mag=10)).load(x, bp)

    with pytest.raises(ValueError, match="sonora_folder is not set"):
        Star(StarParams(teff=1400, mag=10)).load(x, bp)

    # the other folder being set is not enough -- it must be the one for this teff
    with pytest.raises(ValueError, match="phoenix_folder is not set"):
        Star(StarParams(teff=5800, mag=10, sonora_folder=SONORA_DIR)).load(x, bp)


def test_star_construction_forms(make_bandpass):
    """
    Star can be built straight from keywords, or from an existing params
    record with overrides, without the caller ever naming StarParams. The
    override form is what makes it easy to reuse a scene star's model folders
    instead of forgetting them (which fails late and cryptically).
    """
    x = np.arange(1200, 1400, 0.1)
    bp = make_bandpass("J")
    folders = dict(phoenix_folder=PHOENIX_DIR, sonora_folder=SONORA_DIR)

    from_keywords = Star(teff=5800, mag=10, **folders)
    from_record = Star(StarParams(teff=5800, mag=10, **folders))
    assert from_keywords.params == from_record.params

    # overrides copy everything not named -- notably the model folders
    base = StarParams(teff=5800, mag=10, vsini=7, **folders)
    tweaked = Star(base, teff=2300, mag=12)
    assert tweaked.params.phoenix_folder == PHOENIX_DIR
    assert tweaked.params.sonora_folder == SONORA_DIR
    assert (tweaked.params.teff, tweaked.params.mag) == (2300, 12)
    assert tweaked.params.vsini == 7  # untouched fields survive
    assert base.teff == 5800  # and the original record is not mutated

    # the keyword form really loads, and matches the record form
    assert np.allclose(Star(teff=5800, mag=10, **folders).load(x, bp).s,
                       Star(base, vsini=0).load(x, bp).s)
