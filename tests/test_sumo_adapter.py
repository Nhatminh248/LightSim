"""Offline unit and integration tests for the SUMO/RESCO adapter."""

from __future__ import annotations

import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from lightsim.core.engine import SimulationEngine
from lightsim.core.signal import FixedTimeController
from lightsim.core.types import NodeType
from lightsim.io.sumo_adapter import HAS_SUMOLIB, load_sumo_network


def _build_synthetic_sumo_intersection(tmp_path: Path) -> tuple[Path, Path]:
    """Generate a tiny valid 4-leg SUMO intersection with a short edge & mixed arrivals."""
    netconvert = shutil.which("netconvert")
    if not netconvert:
        pytest.skip("netconvert binary not found")

    nod_xml = tmp_path / "nodes.nod.xml"
    edg_xml = tmp_path / "edges.edg.xml"
    net_xml = tmp_path / "mini.net.xml"
    rou_xml = tmp_path / "mini.rou.xml"

    nod_xml.write_text(textwrap.dedent("""\
        <nodes>
            <node id="C" x="0" y="0" type="traffic_light" tlType="static"/>
            <node id="N" x="0" y="100" type="priority"/>
            <node id="S" x="0" y="-100" type="priority"/>
            <node id="E" x="100" y="0" type="priority"/>
            <node id="W" x="-10" y="0" type="priority"/>
        </nodes>
    """))
    # Edge WC is 10 m (< vf*dt = 13.89 m) to exercise two-sided CFL clamping
    edg_xml.write_text(textwrap.dedent("""\
        <edges>
            <edge id="NC" from="N" to="C" numLanes="2" speed="13.89"/>
            <edge id="SC" from="S" to="C" numLanes="2" speed="13.89"/>
            <edge id="EC" from="E" to="C" numLanes="2" speed="13.89"/>
            <edge id="WC" from="W" to="C" numLanes="2" speed="13.89"/>
            <edge id="CN" from="C" to="N" numLanes="2" speed="13.89"/>
            <edge id="CS" from="C" to="S" numLanes="2" speed="13.89"/>
            <edge id="CE" from="C" to="E" numLanes="2" speed="13.89"/>
            <edge id="CW" from="C" to="W" numLanes="2" speed="13.89"/>
        </edges>
    """))
    subprocess.run(
        [netconvert, "-n", str(nod_xml), "-e", str(edg_xml), "-o", str(net_xml),
         "--no-turnarounds", "true", "--no-warnings", "true"],
        check=True,
        capture_output=True,
    )

    lines = [
        "<routes>",
        '    <vType id="pkw" vClass="passenger" length="4.3" minGap="1.5"/>',
    ]
    vid = 0
    for t in range(100, 700, 5):
        lines.append(f'    <vehicle id="ns_{vid}" type="pkw" depart="{t}"><route edges="NC CS"/></vehicle>')
        vid += 1
        lines.append(f'    <vehicle id="sn_{vid}" type="pkw" depart="{t}"><route edges="SC CN"/></vehicle>')
        vid += 1
        lines.append(f'    <vehicle id="we_{vid}" type="pkw" depart="{t}"><route edges="WC CE"/></vehicle>')
        vid += 1
        lines.append(f'    <vehicle id="ew_{vid}" type="pkw" depart="{t}"><route edges="EC CW"/></vehicle>')
        vid += 1
    # Add one mixed-arrival vehicle terminating on NC to verify sink stub conservation
    lines.append(f'    <vehicle id="mix_{vid}" type="pkw" depart="120"><route edges="NC"/></vehicle>')
    lines.append("</routes>")
    rou_xml.write_text("\n".join(lines))
    return net_xml, rou_xml


@pytest.mark.skipif(not HAS_SUMOLIB, reason="sumolib not installed")
def test_sumo_adapter_cfl_turn_ratios_and_conservation(tmp_path: Path) -> None:
    """Adapter must satisfy validate()==[], CFL<=1, sum(beta)==1, and exact mass conservation."""
    net_xml, rou_xml = _build_synthetic_sumo_intersection(tmp_path)
    res = load_sumo_network(
        net_xml,
        rou_xml,
        begin_time=100.0,
        end_time=700.0,
        bin_size_s=300.0,
        dt=1.0,
    )

    assert res.stats["validation_errors"] == 0
    assert res.network.validate() == []
    assert res.stats["jam_density_used"] == pytest.approx(1.0 / 5.8, abs=1e-5)
    assert res.stats["short_edges_cfl_clamped"] >= 1
    assert res.stats["max_two_sided_cfl"] <= 1.0 + 1e-9
    assert res.stats["n_signalized"] == 1
    assert res.stats["sink_stubs_created"] == 1

    # Verify turn ratio conservation == 1.0 and no non-destination link has 0 movements
    mov_sums: dict = {}
    for m in res.network.movements.values():
        mov_sums[m.from_link] = mov_sums.get(m.from_link, 0.0) + m.turn_ratio
    for lid, link in res.network.links.items():
        if res.network.nodes[link.to_node].node_type != NodeType.DESTINATION:
            assert lid in mov_sums, f"Non-destination link {lid} has 0 outbound movements"
            assert mov_sums[lid] == pytest.approx(1.0, abs=1e-10)

    # Full CTM deterministic simulation mass conservation check
    ctrl = FixedTimeController(res.fixed_green_times)
    eng = SimulationEngine(
        network=res.network,
        dt=1.0,
        controller=ctrl,
        demand_profiles=res.demand_profiles,
        stochastic=False,
    )
    eng.reset()
    steps = 600
    for _ in range(steps):
        eng.step()

    total_gen = sum(
        sum(p.get_rate(float(t)) * 1.0 for t in range(steps))
        for p in res.demand_profiles
    )
    accounted = (
        eng.demand_manager.get_total_virtual_queue()
        + eng.get_total_vehicles()
        + eng.state.total_exited
    )
    assert eng.state.total_clamped == pytest.approx(0.0, abs=1e-12)
    assert abs(total_gen - accounted) < 1e-10


@pytest.mark.skipif(not HAS_SUMOLIB, reason="sumolib not installed")
def test_sumo_adapter_rejects_unexpanded_trips(tmp_path: Path) -> None:
    """Passing raw <trip> XML without duarouter expansion must raise a clear ValueError."""
    net_xml, _ = _build_synthetic_sumo_intersection(tmp_path)
    trip_xml = tmp_path / "trips.rou.xml"
    trip_xml.write_text(
        '<routes><trip id="t0" depart="0" from="NC" to="CS"/></routes>'
    )
    with pytest.raises(ValueError, match="duarouter"):
        load_sumo_network(net_xml, trip_xml, begin_time=0.0, end_time=100.0)


@pytest.mark.skipif(not HAS_SUMOLIB, reason="sumolib not installed")
@pytest.mark.parametrize("scen", ["cologne1", "cologne3", "cologne8"])
def test_frozen_resco_cologne_networks_compile_and_conserve(scen: str) -> None:
    """If frozen RESCO Cologne snapshots exist, verify clean ETL, compile, and mass conservation."""
    raw_dir = Path(__file__).resolve().parents[1] / "results" / "phase1" / "cologne" / "raw" / scen
    net_xml = raw_dir / f"{scen}.net.xml"
    exp_rou = raw_dir / f"{scen}.expanded.rou.xml"
    rou_xml = exp_rou if exp_rou.exists() else (raw_dir / f"{scen}.rou.xml")
    if not net_xml.exists() or not rou_xml.exists():
        pytest.skip(f"Frozen RESCO snapshot for {scen} not present")

    res = load_sumo_network(
        net_xml,
        rou_xml,
        begin_time=25200.0,
        end_time=28800.0,
        bin_size_s=300.0,
        dt=1.0,
    )
    assert res.stats["validation_errors"] == 0
    assert res.network.validate() == []
    assert res.stats["max_two_sided_cfl"] <= 1.0 + 1e-9

    # Check 0-movement non-destination trap links (ready for Step 2 F5)
    mov_from = {m.from_link for m in res.network.movements.values()}
    for lid, link in res.network.links.items():
        if res.network.nodes[link.to_node].node_type != NodeType.DESTINATION:
            assert lid in mov_from, f"{scen}: link {lid} has 0 movements"

    eng = SimulationEngine(
        network=res.network,
        dt=1.0,
        controller=FixedTimeController(res.fixed_green_times),
        demand_profiles=res.demand_profiles,
        stochastic=False,
    )
    eng.reset()
    steps = 300
    for _ in range(steps):
        eng.step()

    total_gen = sum(
        sum(p.get_rate(float(t)) * 1.0 for t in range(steps))
        for p in res.demand_profiles
    )
    accounted = (
        eng.demand_manager.get_total_virtual_queue()
        + eng.get_total_vehicles()
        + eng.state.total_exited
    )
    assert eng.state.total_clamped == pytest.approx(0.0, abs=1e-12)
    assert abs(total_gen - accounted) < 1e-10
