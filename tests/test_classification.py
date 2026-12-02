import datetime

import numpy as np
from ceilopyter.ceilo import Ceilo
from ceilopyter.ceilo_raw import CeiloRaw
from numpy import ma

from ceiloclass.classification import (
    Target,
    _adaptive_strong_beta,
    _assemble,
    _beam_saturation,
    _despeckle,
    _extend_cold_to_ice,
    _extend_ice_to_cloud_base,
    _find_attenuated,
    _flood_connected,
    _grow_spent_tails,
    _melt_band_below_ice,
    _source_connected,
    _thin_runs,
    classify,
)
from ceiloclass.model import T0, Model


def test_assemble_precedence():
    shape = (1, 6)
    false = np.zeros(shape, dtype=bool)
    droplet, cold, ice, rain, aerosol = (false.copy() for _ in range(5))
    aerosol[0, 0] = True
    ice[0, 1] = True
    rain[0, 2] = True
    droplet[0, 3] = True  # warm droplet
    droplet[0, 4] = cold[0, 4] = True  # supercooled (cold droplet)
    rain[0, 5] = droplet[0, 5] = True  # liquid on top overwrites rain
    out = _assemble(droplet, cold, ice, rain, aerosol)
    assert out[0].tolist() == [
        Target.AEROSOL,
        Target.ICE,
        Target.DRIZZLE_OR_RAIN,
        Target.DROPLET,
        Target.SUPERCOOLED,
        Target.DROPLET,
    ]


# --- speckle filter ---------------------------------------------------------


def test_despeckle_clears_isolated_pixel():
    target = np.zeros((5, 5), dtype=int)
    target[2, 2] = Target.ICE  # single isolated pixel
    assert _despeckle(target.copy(), 3)[2, 2] == Target.CLEAR


def test_despeckle_keeps_cluster():
    target = np.zeros((5, 5), dtype=int)
    target[2, 2] = target[2, 3] = target[3, 2] = Target.ICE  # 3-pixel cluster
    out = _despeckle(target.copy(), 3)
    assert (out == Target.ICE).sum() == 3


def test_despeckle_disabled():
    target = np.zeros((5, 5), dtype=int)
    target[2, 2] = Target.ICE
    assert _despeckle(target.copy(), 1)[2, 2] == Target.ICE


# --- adaptive backscatter threshold ----------------------------------------


def _beta(values):
    return ma.masked_array(np.asarray(values, dtype=float).reshape(1, -1))


def test_adaptive_strong_beta_bimodal_picks_valley():
    rng = np.random.default_rng(0)
    aerosol = rng.lognormal(np.log(2e-7), 0.18, 20000)
    cloud = rng.lognormal(np.log(1e-5), 0.18, 5000)
    cutoff = _adaptive_strong_beta(_beta(np.concatenate([aerosol, cloud])))
    assert 3e-7 < cutoff < 5e-6  # in the gap between the two modes


def test_adaptive_strong_beta_bimodal_aerosol_not_split_as_cloud():
    # A dry day with two aerosol modes (e.g. boundary-layer + lofted dust), both
    # at aerosol-level backscatter. The upper mode must stay below the threshold
    # (classified aerosol), not be split off as cloud at the valley between them.
    rng = np.random.default_rng(4)
    low = rng.lognormal(np.log(4e-7), 0.15, 20000)
    dust = rng.lognormal(np.log(1e-6), 0.15, 8000)
    cutoff = _adaptive_strong_beta(_beta(np.concatenate([low, dust])))
    assert cutoff > 1.1e-6  # above the dust mode, not in the valley below it


def test_adaptive_strong_beta_anchors_on_lower_peak():
    # Cloud mode out-numbers aerosol; the threshold must still anchor on the
    # lower aerosol mode, not the taller cloud mode.
    rng = np.random.default_rng(1)
    aerosol = rng.lognormal(np.log(2e-7), 0.15, 5000)
    cloud = rng.lognormal(np.log(1e-5), 0.15, 15000)
    cutoff = _adaptive_strong_beta(_beta(np.concatenate([aerosol, cloud])))
    assert cutoff < 2e-6


def test_adaptive_strong_beta_single_mode_uses_shoulder():
    rng = np.random.default_rng(2)
    aerosol = rng.lognormal(np.log(2e-6), 0.2, 20000)
    cutoff = _adaptive_strong_beta(_beta(aerosol))
    assert 2e-6 < cutoff <= 1e-5  # past the peak, below the cap


def test_adaptive_strong_beta_caps_runaway():
    # A single high mode with no separable aerosol mode would run off; the
    # absolute cap keeps it at the physical aerosol ceiling.
    rng = np.random.default_rng(3)
    high = rng.lognormal(np.log(3e-5), 0.25, 20000)
    assert _adaptive_strong_beta(_beta(high)) == 1e-5


def test_adaptive_strong_beta_ignores_molecular_mode():
    # A 532 nm lidar (PollyXT) sees molecular backscatter in clean-air gaps: a
    # small mode near 7e-9, far below any aerosol. It must not anchor the
    # threshold -- the max_peak_ratio cap would then land mid-aerosol-mode
    # (1.7e-7 at Mindelo) and turn the whole marine haze "bright" -> drizzle.
    rng = np.random.default_rng(5)
    molecular = rng.lognormal(np.log(7e-9), 0.3, 3000)
    aerosol = rng.lognormal(np.log(1.5e-6), 0.35, 60000)
    cutoff = _adaptive_strong_beta(_beta(np.concatenate([molecular, aerosol])))
    assert cutoff > 3e-6  # anchored on the real aerosol mode, past its shoulder


def test_adaptive_strong_beta_too_few_samples_returns_default():
    assert _adaptive_strong_beta(_beta(np.full(100, 1e-6))) == 3e-6


# --- freezing-region anchor -------------------------------------------------


def test_extend_cold_to_ice_reaches_ice_base():
    n_time, n_gate = 20, 12
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 9:] = True  # model freezing region: gates 9+
    ice = np.zeros((n_time, n_gate), dtype=bool)
    ice[:, 6:] = True  # depol ice from gate 6 up (3 gates below the model line)
    extended = _extend_cold_to_ice(cold, ice, height)
    assert extended[:, 6:].all()  # cold reaches the ice base
    assert not extended[:, 5].any()  # below the ice base stays warm


def test_extend_cold_to_ice_drops_isolated_pillar():
    n_time, n_gate = 21, 12
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 9:] = True
    ice = np.zeros((n_time, n_gate), dtype=bool)
    ice[:, 7:] = True  # base at gate 7 in every profile
    ice[10, 1:] = True  # one noisy profile: ice almost to the ground
    extended = _extend_cold_to_ice(cold, ice, height)
    assert extended[0, 7:].all() and not extended[0, 6]  # normal base kept
    assert not extended[10, 1:7].any()  # pillar clipped to the smoothed base
    assert extended[10, 7:].all()


def test_extend_cold_to_ice_bridges_thin_low_depol_dip():
    # A thin non-ice band (embedded supercooled layer / near-t0 crystals below
    # the core depol limit) right under the cold base must not sever the flood
    # (the Payerne case); a thick one (the rain shaft) still blocks.
    n_time, n_gate = 20, 30
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 25:] = True
    ice = np.zeros((n_time, n_gate), dtype=bool)
    ice[:, 24] = True  # touches the cold base
    ice[:, 15:23] = True  # solid core below, after a 100 m (1-gate) dip at 23
    extended = _extend_cold_to_ice(cold, ice, height, bridge=150.0)
    assert extended[:, 15:].all()  # dip bridged, cold reaches the deep ice base
    assert not extended[:, 14].any()  # thick low-depol below still blocks


def test_extend_cold_to_ice_crosses_attenuation_void_only_when_abrupt():
    # Heavy rain extinguishes the beam below the freezing region: the observed
    # ice hangs in masked air below the model cold region. The void is crossed
    # when the signal top is still cloud-bright (extinction), but a layer that
    # faded out gradually (aerosol, e.g. lofted dust) is not annexed.
    n_time, n_gate = 20, 30
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 25:] = True
    ice = np.zeros((n_time, n_gate), dtype=bool)
    ice[:, 10:20] = True  # observed ice cloud, top at gate 19, void 20:25
    signal = np.zeros((n_time, n_gate), dtype=bool)
    signal[:, 5:20] = True  # signal dies at gate 19
    bright = np.zeros((n_time, n_gate), dtype=bool)
    bright[:, 8:20] = True  # beam died while still cloud-bright
    extended = _extend_cold_to_ice(cold, ice, height, signal, bright)
    assert extended[:, 10:].all()  # void crossed, cold anchored to the ice
    faded = bright.copy()
    faded[:, 17:] = False  # top gates dim: layer faded out, not extinguished
    unmoved = _extend_cold_to_ice(cold, ice, height, signal, faded)
    assert np.array_equal(unmoved, cold)  # clear air stays a barrier


def test_extend_cold_to_ice_ignores_disconnected_ice():
    n_time, n_gate = 10, 12
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 9:] = True
    ice = np.zeros((n_time, n_gate), dtype=bool)
    ice[:, 2:5] = True  # ice well below, not touching the cold region
    extended = _extend_cold_to_ice(cold, ice, height)
    assert np.array_equal(extended, cold)  # no contiguous path -> unchanged


def test_extend_ice_to_cloud_base_fills_connected_run():
    n_time, n_gate = 6, 20
    height = np.arange(n_gate) * 100.0
    allowed = np.zeros((n_time, n_gate), dtype=bool)
    allowed[:, 5:16] = True  # one contiguous cold-signal run
    ice = np.zeros((n_time, n_gate), dtype=bool)
    ice[:, 12:16] = True  # confirmed ice at the top of the run
    out = _extend_ice_to_cloud_base(ice, allowed, height)
    assert out[:, 5:16].all()  # the whole run is ice
    assert not out[:, :5].any()  # nothing outside the run


def test_extend_ice_to_cloud_base_gap_severs_run():
    n_time, n_gate = 6, 20
    height = np.arange(n_gate) * 100.0
    allowed = np.zeros((n_time, n_gate), dtype=bool)
    allowed[:, 3:8] = True  # lower cold layer, clear air above it
    allowed[:, 10:16] = True  # upper run holding the ice
    ice = np.zeros((n_time, n_gate), dtype=bool)
    ice[:, 13:16] = True
    out = _extend_ice_to_cloud_base(ice, allowed, height)
    assert out[:, 10:16].all()  # upper run filled to its base
    assert not out[:, 3:8].any()  # clear gap: lower layer untouched


def test_extend_ice_to_cloud_base_ignores_iceless_run():
    # A cold layer that touches no ice (e.g. lofted dust) has no seed: unfilled.
    n_time, n_gate = 6, 20
    height = np.arange(n_gate) * 100.0
    allowed = np.zeros((n_time, n_gate), dtype=bool)
    allowed[:, 3:9] = True
    ice = np.zeros((n_time, n_gate), dtype=bool)
    out = _extend_ice_to_cloud_base(ice, allowed, height)
    assert not out.any()


def test_extend_ice_to_cloud_base_clips_transient_deep_run():
    # One profile where e.g. a dust top touches the cloud base makes a single
    # deep run; the rolling-median base floor clips it to its neighbours.
    n_time, n_gate = 21, 20
    height = np.arange(n_gate) * 100.0
    allowed = np.zeros((n_time, n_gate), dtype=bool)
    allowed[:, 8:16] = True
    allowed[10, 2:16] = True  # transient contact reaching much deeper
    ice = np.zeros((n_time, n_gate), dtype=bool)
    ice[:, 12:16] = True
    out = _extend_ice_to_cloud_base(ice, allowed, height)
    assert out[0, 8:16].all()  # normal base kept
    assert not out[10, 2:8].any()  # deep run clipped to the median base
    assert out[10, 8:16].all()


def test_extend_ice_to_cloud_base_skips_grounded_run():
    # A boundary layer whose aerosol top meets a low cloud base is one cold
    # signal run from the ground up to the ice: virga never touches the ground,
    # so a grounded run is left alone (Kenttarova 2024-02-11, ice to the ground
    # under a supercooled stratus for an hour).
    n_time, n_gate = 6, 20
    height = np.arange(n_gate) * 100.0
    allowed = np.zeros((n_time, n_gate), dtype=bool)
    allowed[:, 1:16] = True  # from just above the lowest gate up to the ice
    ice = np.zeros((n_time, n_gate), dtype=bool)
    ice[:, 12:16] = True
    out = _extend_ice_to_cloud_base(ice, allowed, height)
    assert (out == ice).all()  # nothing filled
    assert _extend_ice_to_cloud_base(ice, allowed, height, ground=0.0)[:, 1:16].all()


def test_melt_band_below_ice_reaches_t0_from_ice_base():
    n_time, n_gate = 8, 16
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 6:] = True  # 0 degC line at gate 6
    ice_like = np.zeros((n_time, n_gate), dtype=bool)
    ice_like[:, 9:] = True  # thick depol ice base at gate 9, above t0
    bright = np.zeros((n_time, n_gate), dtype=bool)
    bright[:, 6:] = True
    band = _melt_band_below_ice(ice_like, cold, bright, height)
    assert band[:, 6:9].all()  # band fills from the ice base down to t0
    assert not band[:, 5].any()  # warm side untouched
    assert not band[:, 9:].any()  # the (thick) ice seed itself is excluded


def test_melt_band_below_ice_stops_at_t0():
    n_time, n_gate = 8, 12
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 6:] = True
    ice_like = np.zeros((n_time, n_gate), dtype=bool)
    ice_like[:, 9:] = True
    bright = np.zeros((n_time, n_gate), dtype=bool)
    bright[:, :11] = True  # bright all the way to the ground
    band = _melt_band_below_ice(ice_like, cold, bright, height)
    assert band[:, 6:9].all()
    assert not band[:, :6].any()  # never crosses t0 into the warm region


def test_melt_band_below_ice_requires_ice_above():
    n_time, n_gate = 8, 12
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 6:] = True
    ice_like = np.zeros((n_time, n_gate), dtype=bool)  # no depol ice anywhere
    bright = np.zeros((n_time, n_gate), dtype=bool)
    bright[:, 6:11] = True
    band = _melt_band_below_ice(ice_like, cold, bright, height)
    assert not band.any()  # isolated cold low-depol signal is left as-is


def test_melt_band_below_ice_excludes_patch_buried_in_ice():
    # A low-depol patch below ice but with no bright path down to the warm region
    # (a clear gap beneath it) is reachable from the ice above but NOT from the
    # warm region -> not a melting layer, so excluded. Regression guard: such
    # patches inside an ice cloud must not become drizzle.
    n_time, n_gate = 8, 16
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 4:] = True  # 0 degC at gate 4
    ice_like = np.zeros((n_time, n_gate), dtype=bool)
    ice_like[:, 9:15] = True  # ice cloud gates 9-14
    bright = np.zeros((n_time, n_gate), dtype=bool)
    bright[:, 7:9] = True  # low-depol patch at 7-8, just below the ice
    bright[:, 9:15] = True  # the ice itself is bright
    # gates 4-6 are clear -> the patch has no link down to the warm region
    band = _melt_band_below_ice(ice_like, cold, bright, height)
    assert not band.any()  # buried patch is not melting


def test_thin_runs_keeps_only_thin_runs():
    height = np.arange(10) * 100.0  # 100 m gates
    mask = np.zeros((1, 10), dtype=bool)
    mask[0, 1:3] = True  # 100 m run (thin)
    mask[0, 5:9] = True  # 300 m run (thick)
    out = _thin_runs(mask, height, max_thickness=150.0)
    assert out[0, 1:3].all()
    assert not out[0, 5:9].any()


def test_melt_band_below_ice_bridges_thin_melting_enhancement():
    # The melting layer depolarizes -> a thin ice_like enhancement at the melt
    # level. It is bridged so the band still links the ice base down to the rain.
    n_time, n_gate = 8, 18
    height = np.arange(n_gate) * 100.0  # 100 m gates
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 4:] = True
    ice_like = np.zeros((n_time, n_gate), dtype=bool)
    ice_like[:, 5] = True  # thin (1-gate) melting enhancement just above t0
    ice_like[:, 11:17] = True  # thick real ice cloud
    bright = np.zeros((n_time, n_gate), dtype=bool)
    bright[:, 4:17] = True
    band = _melt_band_below_ice(ice_like, cold, bright, height)
    assert band[:, 5:11].all()  # enhancement bridged; band linked to the rain
    assert not band[:, 11:].any()  # thick ice still excluded


def test_melt_band_below_ice_does_not_bridge_thick_ice():
    # A thick ice layer between t0 and a low-depol patch is NOT bridged: the patch
    # stays out (buried-patch protection preserved).
    n_time, n_gate = 8, 18
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 4:] = True
    ice_like = np.zeros((n_time, n_gate), dtype=bool)
    ice_like[:, 5:10] = True  # thick (400 m) ice barrier above t0
    ice_like[:, 13:17] = True  # upper ice
    bright = np.zeros((n_time, n_gate), dtype=bool)
    bright[:, 4:17] = True
    band = _melt_band_below_ice(ice_like, cold, bright, height)
    assert not band[:, 10:13].any()  # patch above the thick barrier stays ice


def test_melt_band_below_ice_respects_max_depth():
    # A long low-depol column links the warm region to the ice base. A tight
    # max_depth stops the two floods (from the ice above, from the warm below)
    # from meeting, so no melt band forms; a large cap fills the whole column.
    n_time, n_gate = 8, 16
    height = np.arange(n_gate) * 100.0
    cold = np.zeros((n_time, n_gate), dtype=bool)
    cold[:, 2:] = True
    ice_like = np.zeros((n_time, n_gate), dtype=bool)
    ice_like[:, 14:] = True  # ice base at gate 14
    bright = np.zeros((n_time, n_gate), dtype=bool)
    bright[:, 2:14] = True  # 12-gate low-depol column from t0 to the ice base
    full = _melt_band_below_ice(ice_like, cold, bright, height, max_depth=1500.0)
    assert full[:, 2:14].all()  # large cap: floods meet, whole column is melt
    capped = _melt_band_below_ice(ice_like, cold, bright, height, max_depth=250.0)
    assert not capped.any()  # tight cap: floods cannot span the column


# --- _find_attenuated --------------------------------------------------------


_H = np.arange(30) * 100.0  # 100 m gates for the _column tests


def _column(*runs, n_gate=30):
    """A target column from (start, stop, Target) runs; the rest is clear."""
    target = np.full((1, n_gate), Target.CLEAR, dtype=int)
    for start, stop, kind in runs:
        target[0, start:stop] = kind
    return target


def test_find_attenuated_liquid_in_top_run_marks_void_above():
    target = _column((5, 10, Target.AEROSOL), (10, 14, Target.DROPLET))
    bright = np.zeros_like(target, dtype=bool)
    att = _find_attenuated(target, bright, _H)
    assert att[0, 14:].all() and not att[0, :14].any()


def test_find_attenuated_liquid_speck_needs_saturated_integral():
    # With a saturation plateau available, the integral decides for
    # liquid-topped profiles: a liquid speck inside an aerosol column, whose
    # integral is nowhere near the plateau, does not attenuate the void above.
    target = _column((2, 20, Target.AEROSOL))
    target[0, 16] = Target.DROPLET  # 300 m below the run top
    bright = np.zeros_like(target, dtype=bool)
    integral = np.full(target.shape, 0.002)  # a few percent of the plateau
    assert _find_attenuated(target, bright, _H).any()  # no plateau: liquid rule
    att = _find_attenuated(target, bright, _H, integral=integral, saturation=0.03)
    assert not att.any()
    integral[0, 16:] = 0.025  # a real stratus: at the plateau, so attenuated
    att = _find_attenuated(target, bright, _H, integral=integral, saturation=0.03)
    assert att[0, 20:].all()


def test_find_attenuated_liquid_far_below_top_is_not_used():
    # A surface-pass liquid speck under 2 km of aerosol: the beam evidently went
    # on through it, so neither rule 1 nor the saturation population use it.
    target = _column((0, 2, Target.DROPLET), (2, 24, Target.AEROSOL))
    bright = np.zeros_like(target, dtype=bool)
    assert not _find_attenuated(target, bright, _H).any()
    near = _column(
        (0, 2, Target.AEROSOL), (18, 21, Target.DROPLET), (21, 24, Target.AEROSOL)
    )
    assert _find_attenuated(near, bright, _H)[0, 24:].all()  # liquid 300 m below top


def test_find_attenuated_liquid_seen_through_is_not_used():
    # Signal above the liquid layer (a separate higher run) proves the beam got
    # through: only the topmost run decides, and faint cirrus there fades.
    target = _column((10, 14, Target.DROPLET), (20, 23, Target.ICE))
    bright = np.zeros_like(target, dtype=bool)
    assert not _find_attenuated(target, bright, _H).any()


def test_find_attenuated_rain_without_cloud_above():
    # Precipitation needs a cloud above; not seeing one means the beam died in it.
    target = _column((2, 12, Target.DRIZZLE_OR_RAIN), (12, 15, Target.AEROSOL))
    bright = np.zeros_like(target, dtype=bool)
    att = _find_attenuated(target, bright, _H)
    assert att[0, 15:].all() and not att[0, :15].any()
    # With ice above the rain (melting level seen), the rain rule no longer holds.
    topped = _column((2, 12, Target.DRIZZLE_OR_RAIN), (12, 18, Target.ICE))
    assert not _find_attenuated(topped, bright, _H).any()


def test_find_attenuated_abrupt_bright_top():
    target = _column((5, 20, Target.ICE))
    bright = np.zeros_like(target, dtype=bool)
    bright[0, 8:20] = True  # still cloud-bright at the top gate
    assert _find_attenuated(target, bright, _H)[0, 20:].all()
    faded = bright.copy()
    faded[0, 17:] = False  # top gates dim: the layer faded, not extinguished
    assert not _find_attenuated(target, faded, _H).any()


def test_find_attenuated_bright_aerosol_top_stays_clear():
    # Bright but unsourced aerosol (marine haze) at the top is not extinction.
    target = _column((2, 12, Target.AEROSOL))
    bright = np.zeros_like(target, dtype=bool)
    bright[0, 2:12] = True
    assert not _find_attenuated(target, bright, _H).any()


def test_grow_spent_tails_follows_decay_to_the_end_of_signal():
    # A liquid layer whose integral has reached saturation extinguished the
    # beam: it grows along its decaying tail past the 5 % floor, right up to
    # the first gate that rises (a brighter target above stays untouched). A
    # layer the beam passes through (low integral) is left as grown.
    n_gate = 30
    height = np.arange(n_gate) * 100.0
    beta = np.zeros((1, n_gate))
    beta[0, 2:6] = 1e-6
    beta[0, 6:10] = [1e-4, 3e-4, 2e-4, 1e-4]
    beta[0, 10:14] = [3e-5, 1e-5, 2e-6, 5e-7]  # decaying tail
    beta[0, 14:17] = [3e-6, 4e-6, 4e-6]  # a brighter aerosol layer above it
    signal = beta > 0
    droplet = np.zeros_like(signal)
    droplet[0, 6:10] = True
    blocked = np.zeros_like(signal)
    integral = np.cumsum(beta * 100.0, axis=1)  # 0.07 at the liquid top
    out = _grow_spent_tails(
        droplet, signal, blocked, height, ma.array(beta), integral, 0.03
    )
    assert out[0, 6:14].all() and not out[0, 14:].any() and not out[0, :6].any()
    thin = integral * 0.1  # the beam passes through: nothing added
    out = _grow_spent_tails(
        droplet, signal, blocked, height, ma.array(beta), thin, 0.03
    )
    assert (out == droplet).all()


def test_find_attenuated_saturated_integral_marks_void():
    # A column with no detected liquid, no rain and a faded top, but whose
    # backscatter integral has reached the saturation plateau: the beam is gone.
    target = _column(
        (2, 12, Target.AEROSOL), (12, 20, Target.ICE), (20, 22, Target.AEROSOL)
    )
    bright = np.zeros_like(target, dtype=bool)
    integral = np.zeros(target.shape)
    integral[0, 20:] = 0.025  # integral at the top gate (21)
    assert not _find_attenuated(target, bright, _H).any()  # rules 1-3 alone: clear
    att = _find_attenuated(target, bright, _H, integral=integral, saturation=0.03)
    assert att[0, 22:].all() and not att[0, :22].any()
    weak = integral * 0.5  # half of that: 42% of the beam lost, not extinguished
    assert not _find_attenuated(
        target, bright, _H, integral=weak, saturation=0.03
    ).any()
    # Disabled (no saturation) -> integral ignored.
    assert not _find_attenuated(
        target, bright, _H, integral=integral, saturation=None
    ).any()


def test_beam_saturation_is_where_liquid_tops_pile_up():
    rng = np.random.default_rng(0)
    n = 300
    target = np.full((n, 30), Target.CLEAR, dtype=int)
    target[:, 5:12] = Target.AEROSOL
    target[:200, 12:16] = Target.DROPLET  # 200 liquid-topped profiles, top at 15
    integral = np.zeros((n, 30))
    integral[:, 12:] = 0.02
    integral[:200, 15:] = rng.normal(0.03, 0.002, (200, 1))  # plateau at ~0.03
    integral[200:, 11] = 0.5  # non-liquid tops carry wild values: ignored
    signal, liquid = target != Target.CLEAR, target == Target.DROPLET
    sat = _beam_saturation(signal, liquid, integral, _H)
    assert sat is not None and abs(sat - 0.03) < 0.002
    # Too few liquid-topped profiles -> no estimate.
    assert _beam_saturation(signal[:150], liquid[:150], integral[:150], _H) is None


def test_beam_saturation_ignores_thin_layer_majority():
    # A winter day: most liquid-topped profiles are thin ice-fog layers whose
    # integrals spread an order of magnitude below the plateau, and a minority
    # of real stratus profiles form a sharp spike at it. The plateau is the
    # spike, not the median (which would land among the thin layers).
    rng = np.random.default_rng(1)
    n = 700
    target = np.full((n, 30), Target.CLEAR, dtype=int)
    target[:, 5:12] = Target.AEROSOL
    target[:, 12:16] = Target.DROPLET  # every profile liquid-topped, top at 15
    integral = np.zeros((n, 30))
    integral[:450, 15:] = rng.lognormal(np.log(0.002), 0.6, (450, 1))  # thin
    integral[450:, 15:] = rng.normal(0.02, 0.001, (250, 1))  # saturated
    signal, liquid = target != Target.CLEAR, target == Target.DROPLET
    sat = _beam_saturation(signal, liquid, integral, _H)
    assert sat is not None and abs(sat - 0.02) < 0.002


def test_find_attenuated_empty_and_full_profiles():
    empty = _column()
    full = _column((0, 30, Target.DROPLET))
    bright = np.zeros_like(empty, dtype=bool)
    assert not _find_attenuated(empty, bright, _H).any()
    assert not _find_attenuated(full, bright, _H).any()


# --- classify integration ---------------------------------------------------


def _synthetic_ceilo(beta_masked, depol=None):
    start = datetime.datetime(2025, 6, 14)
    time = np.array(
        [start + datetime.timedelta(minutes=i) for i in range(beta_masked.shape[0])]
    )
    rng = np.arange(beta_masked.shape[1]) * 30.0
    raw = CeiloRaw(time, rng, beta_masked, 910.0, depol=depol)
    return Ceilo(raw, ma.filled(beta_masked, 0.0), 1.0, beta=beta_masked, depol=depol)


def _model(tw):
    return Model(tw=tw, extrapolated=np.zeros(tw.shape, dtype=bool))


def _liquid_layer_beta(n_time=4, n_height=200):
    profile = np.zeros(n_height)
    profile[37:44] = [5e-7, 1.5e-6, 4e-6, 1.3e-5, 6e-6, 1.2e-6, 3e-7]  # sharp top
    beta = ma.masked_all((n_time, n_height))
    for t in range(n_time):
        beta[t, profile > 0] = profile[profile > 0]
    return beta


def test_classify_detects_warm_droplet():
    beta = _liquid_layer_beta()
    model = _model(np.full(beta.shape, 290.0))  # warm everywhere
    cls = classify(_synthetic_ceilo(beta), model)
    assert cls.target.shape == beta.shape
    assert cls.droplet[:, 40].all()
    assert (cls.target == Target.DROPLET).any()
    assert not cls.cold.any()  # warm column -> no ice


def test_classify_marks_void_above_liquid_as_attenuated():
    beta = _liquid_layer_beta()  # liquid layer at gates 37..43, nothing above
    model = _model(np.full(beta.shape, 290.0))
    cls = classify(_synthetic_ceilo(beta), model)
    assert (cls.target[:, 44:] == Target.ATTENUATED).all()
    assert cls.attenuated[:, 44:].all()
    assert (cls.target[:, :37] == Target.CLEAR).all()  # below the cloud: clear
    # An aerosol-only column leaves the void above it clear.
    haze = ma.masked_all(beta.shape)
    haze[:, 5:30] = 8e-7
    clear = classify(_synthetic_ceilo(haze), model, strong_beta=3e-6)
    assert not (clear.target == Target.ATTENUATED).any()


def test_classify_beam_saturation_modes():
    beta = _liquid_layer_beta(n_time=4)  # too few profiles to self-calibrate
    model = _model(np.full(beta.shape, 290.0))
    auto = classify(_synthetic_ceilo(beta), model)
    assert auto.beam_saturation is None
    fixed = classify(_synthetic_ceilo(beta), model, beam_saturation=0.03)
    assert fixed.beam_saturation == 0.03
    off = classify(_synthetic_ceilo(beta), model, beam_saturation=None)
    assert off.beam_saturation is None
    # Enough liquid-topped profiles: the plateau is estimated from them.
    many = _liquid_layer_beta(n_time=250)
    est = classify(_synthetic_ceilo(many), _model(np.full(many.shape, 290.0)))
    expected = float((ma.filled(many[0], 0.0) * 30.0).sum())  # one profile's integral
    assert est.beam_saturation is not None
    assert abs(est.beam_saturation - expected) / expected < 0.02


def test_classify_low_depol_cold_layer_is_supercooled():
    beta = _liquid_layer_beta()
    model = _model(np.full(beta.shape, T0 - 5))  # cold everywhere
    depol = ma.zeros(beta.shape)  # spherical -> liquid
    cls = classify(_synthetic_ceilo(beta, depol), model)
    assert (cls.target[:, 40] == Target.SUPERCOOLED).all()


def test_classify_high_depol_cold_layer_is_ice():
    beta = _liquid_layer_beta()
    model = _model(np.full(beta.shape, T0 - 5))
    depol = ma.array(np.full(beta.shape, 0.4))  # non-spherical -> ice
    cls = classify(_synthetic_ceilo(beta, depol), model)
    assert (cls.target[:, 40] == Target.ICE).all()
    assert not (cls.target == Target.SUPERCOOLED).any()


def test_classify_multiple_scattering_top_stays_liquid():
    # Multiple scattering lifts depolarization toward cloud top: low at the base
    # (single scattering), high above. Because the layer has a low-depol base it
    # is genuine liquid, so its high-depol upper gates must NOT be carved out as
    # ice -- contrast test_classify_high_depol_cold_layer_is_ice (uniform high
    # depol, which is real ice).
    beta = _liquid_layer_beta()
    model = _model(np.full(beta.shape, T0 - 5))  # cold -> supercooled
    depol = ma.zeros(beta.shape)
    depol[:, 41:] = 0.4  # high depol from just above the peak upward
    cls = classify(_synthetic_ceilo(beta, depol), model)
    assert (cls.target[:, 40] == Target.SUPERCOOLED).all()  # low-depol base
    assert (cls.target[:, 42] == Target.SUPERCOOLED).all()  # high-depol top, shielded
    assert not (cls.target[:, 37:44] == Target.ICE).any()  # no part of the layer is ice


def test_classify_ice_depol_limit_is_tunable():
    # A uniform depol-0.4 cold layer is ice by default; raising the limit above
    # 0.4 turns it back into liquid, confirming the threshold is wired through.
    beta = _liquid_layer_beta()
    model = _model(np.full(beta.shape, T0 - 5))
    depol = ma.array(np.full(beta.shape, 0.4))
    default = classify(_synthetic_ceilo(beta, depol), model)
    assert (default.target[:, 40] == Target.ICE).all()
    raised = classify(_synthetic_ceilo(beta, depol), model, ice_depol_limit=0.5)
    assert (raised.target[:, 40] == Target.SUPERCOOLED).all()


def test_classify_find_falling_does_not_cut_high_supercooled_top():
    # A cold (-20 C) low-depol supercooled layer whose attenuating top crosses
    # 2 km must not be chopped to ice by find_falling: with depolarization, depol
    # (not the -15 C / 2000 m heuristic) governs where liquid stops growing.
    n_height = 80
    profile = np.zeros(n_height)
    # sharp liquid peak ~1.86 km, attenuating low-depol tail up past 2 km
    profile[60:71] = [
        3e-6,
        1e-5,
        4e-5,
        6e-5,
        3e-5,
        1.5e-5,
        8e-6,
        4e-6,
        2.5e-6,
        1.6e-6,
        1.1e-6,
    ]
    beta = ma.masked_all((4, n_height))
    for t in range(4):
        beta[t, profile > 0] = profile[profile > 0]
    depol = ma.zeros((4, n_height))  # spherical -> liquid
    model = _model(np.full((4, n_height), T0 - 20))  # cold enough for find_falling
    cls = classify(_synthetic_ceilo(beta, depol), model)
    # gate 67 is 2010 m (above the 2000 m find_falling floor) and low-depol
    assert (cls.target[:, 67] == Target.SUPERCOOLED).all()


def test_classify_thin_cirrus_is_ice_via_depol():
    # Faint (sub-threshold) but strongly-depolarizing sub-freezing signal is ice,
    # not aerosol -- the depol-based cold-side split.
    n_time, n_height = 4, 200
    beta = ma.masked_all((n_time, n_height))
    beta[:, 100:110] = 8e-7  # below the strong threshold
    depol = ma.zeros((n_time, n_height))
    depol[:, 100:110] = 0.4
    model = _model(np.full((n_time, n_height), T0 - 20))
    cls = classify(_synthetic_ceilo(beta, depol), model, strong_beta=3e-6)
    assert (cls.target[:, 105] == Target.ICE).all()


def test_classify_weak_depol_boundary_layer_not_flooded_to_ice():
    # A daytime boundary layer of weak (sub-threshold) but strongly-depolarizing
    # aerosol (dust/pollen) below the model 0 degC line must stay aerosol: the
    # cold region anchors to falling ice only through CLOUD-STRENGTH backscatter,
    # so this weak column does not drag the freezing region down to the ground.
    n_time, n_height = 30, 200
    gate = np.arange(n_height)
    beta = ma.masked_all((n_time, n_height))
    beta[:, :120] = 1.5e-6  # weak signal from ground up past the 0 degC line
    depol = ma.zeros((n_time, n_height))
    depol[:, :120] = 0.4  # strongly depolarizing throughout (would be ice_like)
    tw = np.tile(T0 + (100 - gate) * 0.1, (n_time, 1))  # 0 degC at gate 100
    cls = classify(_synthetic_ceilo(beta, depol), _model(tw), strong_beta=3e-6)
    assert (cls.target[:, :100] == Target.AEROSOL).all()  # warm side stays aerosol
    assert not (cls.target[:, :100] == Target.ICE).any()


def test_classify_strong_signal_splits_ice_and_rain_by_temperature():
    n_time, n_height = 4, 200
    gate = np.arange(n_height)
    beta = ma.masked_all((n_time, n_height))
    beta[:, 20:36] = 5e-5  # bright, low (warm) -- wide, so not a liquid layer
    beta[:, 36:150] = 5e-6  # signal bridging the warm layer up to the cold ice
    beta[:, 150:166] = 5e-5  # bright, high (cold)
    tw = np.tile(T0 + (100 - gate) * 0.1, (n_time, 1))  # 0 degC at gate 100
    cls = classify(_synthetic_ceilo(beta), _model(tw), strong_beta=1e-5)
    assert (cls.target[:, 28] == Target.DRIZZLE_OR_RAIN).all()  # warm strong
    assert (cls.target[:, 158] == Target.ICE).all()  # cold strong


def test_classify_melt_band_below_ice_is_drizzle():
    # A bright, wide (non-liquid-layer) column with a depol-ice cap on top and the
    # model 0 degC below the ice base: the cold low-depol band between t0 and the
    # ice base is ice melting into rain, so it classifies as drizzle/rain, not ice.
    n_time, n_height = 4, 200
    gate = np.arange(n_height)
    beta = ma.masked_all((n_time, n_height))
    beta[:, 100:140] = 5e-5  # wide flat strong column -> not a liquid layer
    depol = ma.zeros((n_time, n_height))
    depol[:, 130:140] = 0.4  # depol ice cap on top
    tw = np.tile(T0 + (110 - gate) * 0.1, (n_time, 1))  # 0 degC at gate 110
    cls = classify(_synthetic_ceilo(beta, depol), _model(tw), strong_beta=1e-5)
    assert (cls.target[:, 120] == Target.DRIZZLE_OR_RAIN).all()  # melt band -> rain
    assert (cls.target[:, 135] == Target.ICE).all()  # the depol-ice cap stays ice


def test_classify_ice_rain_boundary_follows_depol_phase_change():
    # A bright precipitation shaft crossing the model 0 degC line: solid ice above
    # (depol ~0.45) melts into rain below, where depolarization drops to ~0.2 --
    # still above the ice/liquid limit but well below the ice-core limit. The
    # ice/rain boundary must follow that depol drop, not flood ice down through
    # the still-depolarizing rain shaft below the melt.
    n_time, n_height = 8, 200
    gate = np.arange(n_height)
    beta = ma.masked_all((n_time, n_height))
    beta[:, 60:160] = 5e-5  # wide flat bright shaft (not a liquid layer)
    depol = ma.zeros((n_time, n_height))
    depol[:, 60:130] = 0.2  # melting / rain below t0: depol dropped, still > 0.15
    depol[:, 130:160] = 0.45  # solid ice above t0
    tw = np.tile(T0 + (130 - gate) * 0.1, (n_time, 1))  # 0 degC at gate 130
    cls = classify(_synthetic_ceilo(beta, depol), _model(tw), strong_beta=1e-5)
    assert (cls.target[:, 145] == Target.ICE).all()  # solid ice stays ice
    # gate 100 is below the melt, depol 0.2 -> rain, not ice dragged down
    assert not (cls.target[:, 100] == Target.ICE).any()
    assert (cls.target[:, 100] == Target.DRIZZLE_OR_RAIN).all()


def test_classify_extends_ice_through_solid_ice_below_model_t0():
    # The legitimate case _extend_cold_to_ice exists for: the model 0 degC is
    # biased high and real, solid ice (depol ~0.45) sits below it not yet melted.
    # The ice-core depol gate must still let the freezing region flood down through
    # it -- so this stays ice, in contrast to the dropped-depol rain shaft above.
    n_time, n_height = 8, 200
    gate = np.arange(n_height)
    beta = ma.masked_all((n_time, n_height))
    beta[:, 60:160] = 5e-5
    depol = ma.zeros((n_time, n_height))
    depol[:, 60:160] = 0.45  # solid ice all the way down (model t0 biased high)
    tw = np.tile(T0 + (130 - gate) * 0.1, (n_time, 1))  # model 0 degC at gate 130
    cls = classify(_synthetic_ceilo(beta, depol), _model(tw), strong_beta=1e-5)
    assert (cls.target[:, 100] == Target.ICE).all()  # solid ice below t0 -> ice


def test_classify_ice_core_limit_does_not_strip_cold_ice_above_t0():
    # The ice-core (0.30) limit is for the DOWNWARD extension only. Above the 0 degC
    # line a moderate depol (0.15-0.30) is still cold ice, not rain: a sub-freezing
    # ice cloud at depol 0.2 must stay ICE, not be relabelled drizzle/rain. (Guards
    # against keying the melt-band removal on the ice-core limit -- regression for
    # the lindenberg-melting-above-t0 case.)
    n_time, n_height = 8, 200
    gate = np.arange(n_height)
    beta = ma.masked_all((n_time, n_height))
    beta[:, 120:160] = 5e-5  # bright cold cloud, entirely above t0
    depol = ma.zeros((n_time, n_height))
    depol[:, 120:160] = 0.2  # ice depol, below the ice-core limit but above 0.15
    tw = np.tile(T0 + (100 - gate) * 0.1, (n_time, 1))  # 0 degC at gate 100
    cls = classify(_synthetic_ceilo(beta, depol), _model(tw), strong_beta=1e-5)
    assert (cls.target[:, 140] == Target.ICE).all()  # cold 0.2-depol cloud -> ice
    assert not (cls.target[:, 120:160] == Target.DRIZZLE_OR_RAIN).any()


def test_classify_cold_strong_signal_without_ice_above_stays_ice():
    # The same column with no depol ice cap: nothing seeds the band, so the cold
    # strong column stays ice (the boundary only moves where depol ice is above).
    n_time, n_height = 4, 200
    gate = np.arange(n_height)
    beta = ma.masked_all((n_time, n_height))
    beta[:, 100:140] = 5e-5
    depol = ma.zeros((n_time, n_height))  # no high depol anywhere
    tw = np.tile(T0 + (110 - gate) * 0.1, (n_time, 1))
    cls = classify(_synthetic_ceilo(beta, depol), _model(tw), strong_beta=1e-5)
    # The cold region stays ice (the boundary is not raised without depol ice).
    assert (cls.target[:, 115:140] == Target.ICE).all()


def test_classify_warm_bright_layer_without_cloud_above_is_aerosol():
    # A bright warm layer with no hydrometeor source above it is aerosol, not
    # drizzle -- precipitation must fall from a cloud. This is the bright,
    # humidified marine boundary layer (sea-salt haze) at Mindelo, whose
    # backscatter clears the cloud threshold yet has no parent cloud.
    n_time, n_height = 6, 200
    band = ma.masked_all((n_time, n_height))
    band[:, 20:36] = 5e-6  # bright, wide, flat warm layer -> not a liquid layer
    model = _model(np.full((n_time, n_height), 290.0))  # warm everywhere

    lone = classify(_synthetic_ceilo(band), model, strong_beta=3e-6)
    assert (lone.target[:, 28] == Target.AEROSOL).all()  # no source above
    assert not (lone.target == Target.DRIZZLE_OR_RAIN).any()

    # Disabling the gate restores the old behaviour (any bright warm = drizzle).
    ungated = classify(
        _synthetic_ceilo(band), model, strong_beta=3e-6, drizzle_source_window=-1
    )
    assert (ungated.target[:, 28] == Target.DRIZZLE_OR_RAIN).all()


def test_classify_warm_bright_layer_below_cloud_stays_drizzle():
    # The same bright warm layer, now CONNECTED through continuous signal up to a
    # liquid cloud above it, has a hydrometeor source and is kept as drizzle --
    # the fix must not break real sub-cloud drizzle.
    n_time, n_height = 6, 200
    beta = ma.masked_all((n_time, n_height))
    beta[:, 20:36] = 5e-6  # bright warm layer (the would-be drizzle)
    beta[:, 36:60] = 8e-7  # weak signal bridging it up to the cloud base
    beta[:, 60:67] = [5e-7, 1.5e-6, 4e-6, 1.3e-5, 6e-6, 1.2e-6, 3e-7]  # liquid cloud
    model = _model(np.full((n_time, n_height), 290.0))
    cls = classify(_synthetic_ceilo(beta), model, strong_beta=3e-6)
    assert (cls.target[:, 63] == Target.DROPLET).all()  # the cloud above
    assert (cls.target[:, 28] == Target.DRIZZLE_OR_RAIN).all()  # drizzle below it


def test_classify_bright_blob_below_disconnected_cirrus_is_aerosol():
    # A near-surface bright warm blob with clear air between it and an isolated
    # high cirrus must stay aerosol: the cirrus is not its source. Guards against
    # the "any ice anywhere above" rule that classified ground aerosol as drizzle
    # at Mindelo because of a single despeckled cirrus pixel kilometres above.
    n_time, n_height = 6, 200
    gate = np.arange(n_height)
    beta = ma.masked_all((n_time, n_height))
    beta[:, 5:18] = 5e-6  # bright warm near-surface blob
    beta[:, 150:153] = 5e-6  # isolated cirrus, far above, clear air between
    # warm below, sub-freezing only up where the cirrus sits -> cirrus is ice
    tw = np.tile(T0 + (120 - gate) * 0.2, (n_time, 1))  # 0 degC at gate 120
    cls = classify(_synthetic_ceilo(beta), _model(tw), strong_beta=3e-6)
    assert (cls.target[:, 151] == Target.ICE).all()  # the cirrus is ice
    assert (cls.target[:, 11] == Target.AEROSOL).all()  # blob not sourced by it
    assert not (cls.target[:, :120] == Target.DRIZZLE_OR_RAIN).any()


def test_source_connected_bridges_small_gap_not_large():
    # A thin clear gap (a screened melting-layer notch) between a column and the
    # cloud above is bridged up to `max_gap` gates; a longer gap (Mindelo) is not.
    signal = np.ones((1, 20), dtype=bool)
    cloud = np.zeros((1, 20), dtype=bool)
    cloud[0, 15] = True  # the source sits above the gap
    signal[0, 8:11] = False  # 3-gate clear gap below the cloud
    assert not _source_connected(cloud, signal, 0)[0, 5]  # default: gap breaks it
    assert _source_connected(cloud, signal, 0, max_gap=3)[0, 5]  # bridged
    signal[0, 8:13] = False  # widen to a 5-gate gap
    assert not _source_connected(cloud, signal, 0, max_gap=3)[0, 5]  # too wide


def test_flood_connected_fills_region_not_diagonal_or_detached():
    allowed = np.zeros((5, 5), dtype=bool)
    allowed[0:3, 1] = True  # an L-shaped region...
    allowed[2, 1:4] = True
    allowed[3, 4] = True  # ...touching this only diagonally
    allowed[4, 0] = True  # and a detached pixel
    seed = np.zeros_like(allowed)
    seed[0, 1] = True
    out = _flood_connected(seed, allowed)
    assert out[0:3, 1].all() and out[2, 1:4].all()  # the whole L is filled
    assert not out[3, 4]  # diagonal contact is not connectivity
    assert not out[4, 0]  # detached region untouched


def test_classify_drizzle_shaft_under_broken_cloud_stays_whole():
    # A drizzle shaft under a broken cloud deck: the signal path from shaft to
    # cloud is only continuous in some profiles, but the shaft is one contiguous
    # bright region. The source gate must decide per shaft, not shred it into
    # per-profile drizzle/aerosol stripes (the Kenttarova cumulus case) -- while
    # a cloud-free bright layer merely touching the shaft in time (the Mindelo
    # haze) must stay aerosol.
    n_time, n_height = 9, 200
    cloud = [5e-7, 1.5e-6, 4e-6, 1.3e-5, 6e-6, 1.2e-6, 3e-7]
    beta = ma.masked_all((n_time, n_height))
    beta[:, 20:36] = 5e-6  # the bright warm shaft, in every profile
    beta[:6, 60:67] = cloud  # cloud above, first six profiles
    beta[:3, 36:60] = 8e-7  # continuous bridge to the cloud, first three only
    # profiles 3-5: a wide screened gap (gates 36:60, way over the bridgeable
    # notch) severs the shaft from its cloud; profiles 6-8: no cloud at all.
    model = _model(np.full((n_time, n_height), 290.0))
    cls = classify(_synthetic_ceilo(beta), model, strong_beta=3e-6)
    assert (cls.target[:6, 63] == Target.DROPLET).all()  # the cloud deck
    assert (cls.target[:3, 28] == Target.DRIZZLE_OR_RAIN).all()  # sourced
    # severed profiles ride the shaft: cloud above + connected to sourced rain
    assert (cls.target[3:6, 28] == Target.DRIZZLE_OR_RAIN).all()
    # cloud-free profiles touching the shaft do not: haze stays aerosol
    assert (cls.target[6:, 28] == Target.AEROSOL).all()


def test_classify_deep_warm_column_without_source_is_drizzle():
    # Heavy rain extinguishes the beam below the melting level: no liquid or ice
    # is ever detected above, yet the column itself is evidence -- aerosol never
    # sustains cloud-strength backscatter over >2 km of depth (the Juelich
    # case). Such a column is rain even with nothing detected above it.
    n_time, n_height = 4, 200
    beta = ma.masked_all((n_time, n_height))
    beta[:, 5:80] = 5e-6  # 2.2 km contiguous bright warm column, nothing above
    model = _model(np.full((n_time, n_height), 290.0))
    cls = classify(_synthetic_ceilo(beta), model, strong_beta=3e-6)
    assert (cls.target[:, 40] == Target.DRIZZLE_OR_RAIN).all()


def test_classify_mid_depth_column_joins_shaft_but_not_alone():
    # A 1.5 km bright warm column is not deep enough to prove rain by itself,
    # but beside a self-evident deep rain column it joins the shaft; the same
    # column isolated in clear air stays aerosol.
    n_time, n_height = 9, 200
    beta = ma.masked_all((n_time, n_height))
    beta[:3, 5:80] = 5e-6  # deep (2.2 km) rain columns
    beta[3:5, 5:55] = 5e-6  # 1.5 km columns touching them in time
    # profile 5 stays fully clear, isolating the rest
    beta[6:, 5:55] = 5e-6  # identical 1.5 km columns, no rain anywhere near
    model = _model(np.full((n_time, n_height), 290.0))
    cls = classify(_synthetic_ceilo(beta), model, strong_beta=3e-6)
    assert (cls.target[:3, 40] == Target.DRIZZLE_OR_RAIN).all()  # deep = rain
    assert (cls.target[3:5, 30] == Target.DRIZZLE_OR_RAIN).all()  # joined
    assert (cls.target[6:, 30] == Target.AEROSOL).all()  # isolated = aerosol


def test_classify_drizzle_bridges_thin_melt_gap():
    # A drizzle column capped by depol ice, with a thin masked notch (the screened
    # melting-layer backscatter minimum) between them: the notch must not sever the
    # drizzle from its ice source and drop it to aerosol (the Lindenberg case).
    n_time, n_height = 4, 200
    gate = np.arange(n_height)
    beta = ma.masked_all((n_time, n_height))
    beta[:, 80:120] = 5e-5  # bright wide warm column (drizzle), below the notch
    beta[:, 122:140] = 5e-5  # bright column above the notch, up to the ice
    # gates 120:122 left masked = the screened melt notch (~60 m at 30 m gates)
    depol = ma.zeros((n_time, n_height))
    depol[:, 130:140] = 0.4  # depol ice cap on top
    tw = np.tile(T0 + (128 - gate) * 0.1, (n_time, 1))  # 0 degC at gate 128
    cls = classify(_synthetic_ceilo(beta, depol), _model(tw), strong_beta=1e-5)
    assert (cls.target[:, 135] == Target.ICE).all()  # the depol-ice cap
    assert (cls.target[:, 100] == Target.DRIZZLE_OR_RAIN).all()  # drizzle below notch
    assert not (cls.target[:, 80:120] == Target.AEROSOL).any()


def test_classify_weak_signal_is_aerosol():
    n_time, n_height = 4, 200
    beta = ma.masked_all((n_time, n_height))
    beta[:, 20:30] = 8e-7  # weak and flat
    cls = classify(
        _synthetic_ceilo(beta),
        _model(np.full((n_time, n_height), 290.0)),
        strong_beta=3e-6,
    )
    assert (cls.target[:, 25] == Target.AEROSOL).all()
    assert cls.strong_beta == 3e-6


def test_classify_faint_cirrus_base_recovered_as_ice():
    # No depol: a faint cirrus deck straddling the -25 degC line. The deep-cold
    # guard marks only the upper part; the base (between 0 and -25 degC, below
    # the backscatter threshold) is contiguous with it and must be filled as
    # ice, not left as a flat aerosol band at the -25 isotherm (the DA10 case).
    n_time, n_height = 6, 300
    height = np.arange(n_height) * 30.0
    beta = ma.masked_all((n_time, n_height))
    beta[:, 150:231] = 8e-7  # faint contiguous deck, 4.5-6.9 km
    tw = np.tile(285.0 - 0.006 * height, (n_time, 1))  # -25 degC at ~6.1 km
    cls = classify(_synthetic_ceilo(beta), _model(tw), strong_beta=3e-6)
    assert (cls.target[:, 210] == Target.ICE).all()  # deep-cold part (guard)
    assert (cls.target[:, 160] == Target.ICE).all()  # recovered base (fill)
    assert not (cls.target[:, 150:231] == Target.AEROSOL).any()


def test_classify_cold_elevated_aerosol_without_ice_stays_aerosol():
    # A faint cold elevated aerosol layer (lofted dust reaches ~-19 degC) that
    # touches no ice has no seed for the fill and must stay aerosol.
    n_time, n_height = 6, 300
    height = np.arange(n_height) * 30.0
    beta = ma.masked_all((n_time, n_height))
    beta[:, 100:141] = 8e-7  # faint layer 3.0-4.2 km, all warmer than -25 degC
    tw = np.tile(285.0 - 0.006 * height, (n_time, 1))
    cls = classify(_synthetic_ceilo(beta), _model(tw), strong_beta=3e-6)
    assert (cls.target[:, 120] == Target.AEROSOL).all()
    assert not (cls.target == Target.ICE).any()


def test_classify_fill_passes_droplet_layer_and_keeps_it_supercooled():
    # A supercooled liquid layer embedded in the faint cirrus run: the fill
    # passes through it to the virga below, which becomes ice, while the liquid
    # gates keep droplet precedence (SUPERCOOLED).
    n_time, n_height = 6, 300
    height = np.arange(n_height) * 30.0
    profile = np.zeros(n_height)
    profile[150:231] = 8e-7  # faint deck as above
    profile[181:188] = [5e-7, 1.5e-6, 4e-6, 1.3e-5, 6e-6, 1.2e-6, 8e-7]  # liquid
    beta = ma.masked_all((n_time, n_height))
    for t in range(n_time):
        beta[t, profile > 0] = profile[profile > 0]
    tw = np.tile(285.0 - 0.006 * height, (n_time, 1))
    cls = classify(_synthetic_ceilo(beta), _model(tw), strong_beta=3e-6)
    assert (cls.target[:, 184] == Target.SUPERCOOLED).all()  # the liquid peak
    assert (cls.target[:, 160] == Target.ICE).all()  # virga below it, recovered


def test_classify_depol_path_does_not_fill_low_depol_base():
    # With depolarization the fill is not used: a faint low-depol band under a
    # depol-confirmed cirrus stays aerosol (genuine ice virga would depolarize).
    n_time, n_height = 6, 300
    height = np.arange(n_height) * 30.0
    beta = ma.masked_all((n_time, n_height))
    beta[:, 150:231] = 8e-7
    depol = ma.zeros((n_time, n_height))
    depol[:, 190:231] = 0.4  # upper part depol-confirmed ice
    tw = np.tile(285.0 - 0.006 * height, (n_time, 1))
    cls = classify(_synthetic_ceilo(beta, depol), _model(tw), strong_beta=3e-6)
    assert (cls.target[:, 210] == Target.ICE).all()
    assert (cls.target[:, 160] == Target.AEROSOL).all()
