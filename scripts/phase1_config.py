"""Single Source of Truth for Phase 1 experimental parameters in LightSim."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FDParams:
    """Strict triangular fundamental diagram (FD) parameters.

    Independent inputs: vf, kj, q_max, dt, cell_length.
    Derived quantities (k_crit, w, q_apex, cfl_ratio) are computed
    analytically to prevent shape inconsistencies (triangular vs. trapezoidal).
    """

    vf: float
    kj: float
    q_max: float
    dt: float = 1.0
    cell_length: float = 15.0

    @property
    def k_crit(self) -> float:
        """Critical density (veh/m/lane) at capacity."""
        return self.q_max / self.vf

    @property
    def w(self) -> float:
        """Backward congestion wave speed (m/s) enforcing a triangular FD."""
        return self.q_max / (self.kj - self.k_crit)

    @property
    def q_apex(self) -> float:
        """Intersection capacity (veh/s/lane) of free-flow and congested arms."""
        return (self.vf * self.w * self.kj) / (self.vf + self.w)

    @property
    def cfl_ratio(self) -> float:
        """Two-sided Courant-Friedrichs-Lewy (CFL) number; must stay <= 1.0."""
        return max(self.vf, self.w) * self.dt / self.cell_length


@dataclass(frozen=True)
class UpstreamFDParams:
    """Upstream LightSim FD tuple where wave speed w is specified independently.

    Used as an audit reference to demonstrate that the upstream defaults
    produce a flat-top trapezoidal FD (q_apex > q_max) rather than triangular.
    """

    vf: float
    w: float
    kj: float
    q_max: float

    @property
    def q_apex(self) -> float:
        """Unclipped apex flow at the intersection of the two FD branches."""
        return (self.vf * self.w * self.kj) / (self.vf + self.w)

    @property
    def is_triangular(self) -> bool:
        """Return True iff the specified parameters form a strict triangle."""
        return abs(self.q_apex - self.q_max) < 1e-9


# SUMO Krauss-aligned triangular baseline (5.0 m veh + 2.5 m minGap => kj = 1/7.5)
PURE_CAR_FD = FDParams(vf=13.89, kj=1.0 / 7.5, q_max=0.50, dt=1.0, cell_length=15.0)
UPSTREAM_DEFAULT_FD = UpstreamFDParams(vf=13.89, w=5.56, kj=0.15, q_max=0.50)


@dataclass(frozen=True)
class ExperimentProtocol:
    """Shared horizon and RNG seed protocol across LightSim and SUMO runs."""

    seeds: tuple[int, ...] = (42, 123, 456, 789, 1024)
    warmup_seconds: int = 600
    eval_seconds: int = 3600

    @property
    def total_seconds(self) -> int:
        """Total simulation duration (warmup + evaluation) in seconds."""
        return self.warmup_seconds + self.eval_seconds


EXPERIMENT_PROTOCOL = ExperimentProtocol()


@dataclass(frozen=True)
class MixedTrafficConfig:
    """Literature-anchored nominal parameters for 1D mixed-traffic sensitivity.

    Separates dynamic discharge packing (eta_sat) from static queue packing
    (eta_jam_mc) so average PCU does not cancel out of wave speed w(alpha).
    """

    alpha_levels: tuple[float, ...] = (0.0, 0.30, 0.60, 0.85)
    # Urban two-way speed caps (TT 31/2019 & 38/2024/TT-BGTVT; Minh & Sano 2003)
    vf_car: float = 13.89
    vf_mc: float = 11.11
    # Linear 1st-order Dynamic PCE approximation during discharge (Minh & Sano 2003; Kariyana et al. 2022)
    eta_sat_base: float = 0.30
    eta_sat_slope: float = 0.08
    # Static area-packing ratio at jam density (~0.95 mc/m/lane vs. 0.133 car/m/lane)
    eta_jam_mc: float = 0.14
    # Start-up lost time (s): car per HCM 2010; motorcycle literature-informed prior
    tau_lost_car: float = 2.0
    tau_lost_mc: float = 1.0


MIXED_TRAFFIC_CONFIG = MixedTrafficConfig()


def validate_fd(fd: FDParams) -> None:
    """Verify physical positivity, triangular geometry, and two-sided CFL."""
    assert fd.vf > 0 and fd.kj > 0 and fd.q_max > 0, "FD speeds, density, and capacity must be positive."
    assert fd.dt > 0 and fd.cell_length > 0, "Discretization steps dt and cell_length must be positive."
    # Check k_crit < kj before accessing fd.w to avoid zero/negative division
    assert 0.0 < fd.k_crit < fd.kj, f"Invalid regime: k_crit={fd.k_crit:.6f} must be in (0, kj={fd.kj:.6f})."
    assert abs(fd.q_apex - fd.q_max) < 1e-9, (
        f"FD is not strictly triangular: q_apex={fd.q_apex:.6f} != q_max={fd.q_max:.6f}."
    )
    assert fd.cfl_ratio <= 1.0, f"Two-sided CFL violated: cfl_ratio={fd.cfl_ratio:.4f} > 1.0."


if __name__ == "__main__":
    validate_fd(PURE_CAR_FD)
    print("=== PURE_CAR_FD (Triangular, SUMO Krauss-aligned) ===")
    print(f"  vf={PURE_CAR_FD.vf:.2f} m/s, kj={PURE_CAR_FD.kj:.6f} veh/m/lane, q_max={PURE_CAR_FD.q_max:.2f} veh/s/lane")
    print(f"  k_crit={PURE_CAR_FD.k_crit:.6f} veh/m/lane, w={PURE_CAR_FD.w:.6f} m/s")
    print(f"  q_apex={PURE_CAR_FD.q_apex:.9f} veh/s/lane, cfl_ratio={PURE_CAR_FD.cfl_ratio:.4f}")
    print("=== UPSTREAM_DEFAULT_FD (Audit Reference) ===")
    print(
        f"  q_apex={UPSTREAM_DEFAULT_FD.q_apex:.6f} vs q_max={UPSTREAM_DEFAULT_FD.q_max:.2f} "
        f"(is_triangular={UPSTREAM_DEFAULT_FD.is_triangular})"
    )
