"""1D PCE-rescaled mixed-traffic Fundamental Diagram (FD) wrapper for LightSim.

Provides a minimalist, literature-anchored single-class CTM parameterization for
car-motorcycle streams used in Phase 1 to compare ``single_pcu`` vs.
``dual_factor`` scaling and diagnose the structural limits of 1D PCE scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .network import Network


@dataclass(frozen=True)
class MixedTrafficSpec:
    """Nominal pure-car baseline and motorcycle equivalence parameters.

    Defaults match the Phase 1 SUMO Krauss-aligned car baseline and
    literature-anchored Vietnamese urban mixed-traffic priors (TT 31/2019 &
    38/2024/TT-BGTVT, Minh & Sano 2003, Kariyana et al. 2022, HCM 2010).
    """

    vf_car: float = 13.89        # m/s  (50 km/h urban arterial car cap)
    vf_mc: float = 11.11         # m/s  (40 km/h urban motorcycle speed)
    q_car: float = 0.50          # veh/s/lane  (1800 veh/h/lane pure-car capacity)
    kj_car: float = 1.0 / 7.5    # veh/m/lane  (5.0 m length + 2.5 m minGap)
    eta_sat_base: float = 0.30   # PCU/mc  discharge equivalence at alpha_mc -> 0
    eta_sat_slope: float = 0.08  # PCU/mc  linear platoon reduction with alpha_mc
    eta_jam_mc: float = 0.14     # PCU/mc  static area-packing ratio at jam
    tau_lost_car: float = 2.0    # s  pure-car start-up lost time (HCM 2010)
    tau_lost_mc: float = 1.0     # s  motorcycle start-up lost time prior


@dataclass(frozen=True)
class MixedFDParams:
    """Derived 1D triangular FD parameters for a given motorcycle share."""

    alpha_mc: float       # motorcycle share in [0, 1]
    mode: str             # "dual_factor" or "single_pcu"
    p_sat: float          # mean dynamic PCU during saturated discharge
    p_jam: float          # mean static PCU at jam density
    vf: float             # m/s  effective free-flow speed
    w: float              # m/s  derived backward congestion wave speed
    kj: float             # veh/m/lane  effective jam density
    q_max: float          # veh/s/lane  effective lane capacity
    k_crit: float         # veh/m/lane  critical density (q_max / vf)
    tau_lost_eff: float   # s  composition-weighted start-up lost time


def compute_mixed_fd(
    alpha_mc: float,
    mode: str = "dual_factor",
    spec: MixedTrafficSpec | None = None,
) -> MixedFDParams:
    """Compute effective 1D triangular FD parameters for a mixed-traffic stream.

    In ``single_pcu`` mode, the same mean PCU scales both capacity and jam
    density (``p_jam = p_sat``), causing PCU to cancel algebraically out of
    ``w`` and making backward wave speed increase non-physically as ``vf``
    drops. In ``dual_factor`` mode, static jam packing (``p_jam``) is separated
    from dynamic discharge packing (``p_sat``).
    """
    if not (0.0 <= alpha_mc <= 1.0):
        raise ValueError(f"alpha_mc must be in [0, 1], got {alpha_mc}")
    if mode not in ("dual_factor", "single_pcu"):
        raise ValueError(f"mode must be 'dual_factor' or 'single_pcu', got {mode!r}")
    if spec is None:
        spec = MixedTrafficSpec()

    vf = (1.0 - alpha_mc) * spec.vf_car + alpha_mc * spec.vf_mc

    # First-order dynamic PCU decreases as motorcycles form homogeneous platoons.
    eta_sat = spec.eta_sat_base - spec.eta_sat_slope * alpha_mc
    p_sat = (1.0 - alpha_mc) + alpha_mc * eta_sat

    if mode == "single_pcu":
        p_jam = p_sat
    else:
        p_jam = (1.0 - alpha_mc) + alpha_mc * spec.eta_jam_mc

    q_max = spec.q_car / p_sat
    kj = spec.kj_car / p_jam
    k_crit = q_max / vf

    if kj <= k_crit:
        raise ValueError(
            f"Invalid FD: kj ({kj:.4f}) must exceed k_crit ({k_crit:.4f})"
        )

    # Enforce strict triangular FD geometry: w = Q / (k_j - k_crit).
    w = q_max / (kj - k_crit)

    tau_lost_eff = (
        (1.0 - alpha_mc) * spec.tau_lost_car + alpha_mc * spec.tau_lost_mc
    )

    return MixedFDParams(
        alpha_mc=alpha_mc,
        mode=mode,
        p_sat=p_sat,
        p_jam=p_jam,
        vf=vf,
        w=w,
        kj=kj,
        q_max=q_max,
        k_crit=k_crit,
        tau_lost_eff=tau_lost_eff,
    )


def apply_mixed_traffic_fd(
    net: Network,
    alpha_mc: float,
    mode: str = "dual_factor",
    apply_lost_time: bool = True,
    spec: MixedTrafficSpec | None = None,
) -> MixedFDParams:
    """Apply 1D mixed-traffic FD parameters to a logical ``Network`` in-place.

    Updates cell FD attributes (``free_flow_speed``, ``wave_speed``,
    ``jam_density``, ``capacity``) and optionally phase ``lost_time`` before
    ``net.compile(dt)`` so the compiled CTM hot loop incurs zero runtime
    overhead. Cell lengths and cell counts are intentionally preserved to avoid
    discretization grid shifts when sweeping ``alpha_mc``.
    """
    params = compute_mixed_fd(alpha_mc=alpha_mc, mode=mode, spec=spec)

    for link in net.links.values():
        for cell in link.cells:
            cell.free_flow_speed = params.vf
            cell.wave_speed = params.w
            cell.jam_density = params.kj
            cell.capacity = params.q_max

    if apply_lost_time:
        for node in net.nodes.values():
            for phase in node.phases:
                phase.lost_time = params.tau_lost_eff

    return params


