"""Cooling transitions through the real 5R1C solver and coupled accounting."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from MoosasPy.simulation.airflow.balance import BalanceModel, BalanceParameters
from MoosasPy.simulation.airflow.runner import AirflowResult, AirflowZoneResult
from MoosasPy.simulation.coupling import energy_airflow as ea


def run_room(tmp_path, enabled, *, ideal=True, reference=26., outdoor=33., flows=None):
    # One 40 m² office. Supply fixed Energy and airflow inputs, solve the thermal state.
    n = len(enabled)
    zone = dict(userName="A", zone_name="Office", prjIndex=1, zone_area=40., zone_ppsm=.1,
                zone_equipment=12.5, zone_lighting=0., zone_c_temp=26., zone_h_temp=18.,
                hvac_enabled=list(enabled) + [0.] * (8760 - n))
    c = object.__new__(ea.EnergyAirflowCoupler)
    c.model, c.paths, c._gain_cache = SimpleNamespace(spaceList=[]), [], {}
    c.weather = SimpleNamespace(temperature=np.full(8760, outdoor))
    paths = SimpleNamespace(workspace=str(tmp_path))
    c.runtime = {"vent_paths": paths}
    c.networkDict = dict(zones={"A": zone}, paths={}, thermal=dict(
        backend="5r1c", ideal_hvac=ideal, initial_temperature_c=30., relaxation=1.))
    b = BalanceModel()
    b.zone_ids, b.index, b.parameters = ("A",), {"A": 0}, BalanceParameters()
    b.programs, b.gain_resolver = {"A": zone}, c._resolve_gain_value
    b.area, b.volume, b.cm = np.array([40.]), np.array([120.]), np.array([6.6e6])
    b.am, b.at, b.hem, b.hw = [np.array([v]) for v in (100., 180., 70., 40.)]
    b.coupling = np.zeros((1, 1))
    energy = dict(start_hour=0, temperature_hourly=[reference]*n, volume_m3=120.,
                  cooling_cop=3., cooling_hourly=[.025]*n, heating_hourly=[0.]*n,
                  Lighting_hourly=[0.]*n)
    room = AirflowZoneResult("A", "z001", 0., 120., (), ())
    with (patch.object(type(c), "energyTask", return_value={"A": energy}),
          patch.object(type(c), "buildBalanceModel", return_value=b),
          patch.object(type(c), "_ensure_runtime_workspace"),
          patch.object(ea.VentPaths, "create", return_value=paths),
          patch.object(ea, "_write_project_temperatures"),
          patch.object(ea, "AirflowRunner") as runner):
        runner.return_value.run.side_effect = [
            AirflowResult(zones=(room,), workspace=SimpleNamespace(path=str(tmp_path)),
                          mass_flow_matrix_kg_s=np.array([[0., m], [m, 0.]]))
            for m in (flows or [.04] * (2*n))]
        return c.coupledTask(start_hoy=0, end_hoy=n-1, iteration=2, preheat=0,
                             mode="ping-pong", sigma=0.)["Office"]


@pytest.mark.parametrize("reference", [26., 40.])
def test_controlled_start_and_incremental_electricity(tmp_path, reference):
    r = run_room(tmp_path, [0, 1, 1], reference=reference)
    hot, *controlled = r["Temperature"]
    assert 30 < hot < 40
    assert controlled == pytest.approx([26., 26.])
    assert r["Comfort"][1:] == [1, 1]
    assert r["startup_cooling_event"] == [False, True, False]
    extra = 1.205 * 1006 * 120 * max(0., hot - reference) / (3.6e6 * 40 * 3)
    assert r["startup_cooling_load"] == pytest.approx([0., extra, 0.])
    assert r["total_energy_vent"] == pytest.approx([0., .025 + extra, .025])


@pytest.mark.parametrize("ideal", [True, False])
def test_first_sample_is_not_a_start_and_restart_counts_once(tmp_path, ideal):
    r = run_room(tmp_path, [1, 1, 0, 1], ideal=ideal)
    assert r["startup_cooling_event"] == [False, False, False, True]
    assert r["startup_cooling_load"][-1] > 0


@pytest.mark.parametrize("outdoor, flow", [(33., .08), (14., .25)])
def test_averaged_middle_hour_does_not_create_a_restart(tmp_path, outdoor, flow):
    # The middle hour alone misses the flow tolerance. At 33 C both trials cool.
    # At 14 C only one cools, so no off-to-on transition can be established.
    r = run_room(tmp_path, [1, 1, 1], outdoor=outdoor, flows=[.04, .04, .04, flow, .04, .04])
    assert r["Temperature"][::2] == pytest.approx([26., 26.])
    if outdoor == 33.:
        assert r["total_base_load"] == pytest.approx([.025] * 3)
    else:
        assert r["Temperature"][1] < 25.
    assert r["startup_cooling_event"] == [False] * 3
