"""Direct sky visibility and transmitted solar gains in the airflow coupler."""

from types import SimpleNamespace

import numpy as np
import pytest

from MoosasPy.simulation.coupling import energy_airflow as ea


def _opening(name, x, zone, normal, outward=None, *, source=-1, kind='glazing'):
    glazing = SimpleNamespace(area=2., SHGC=.4, normal=ea.Vector(normal))
    return ea.AfnPath(userName=name, pathType=kind, pathHeight=1., pathWidth=2.,
                      position_x=x, position_z=1., fromZone=source, toZone=zone,
                      orientation=outward, geometry=glazing)


def _couple(monkeypatch, paths, patch_index, scene='stub.geo'):
    sky = np.zeros((145, 8760))
    sky[patch_index, 11] = 500.
    zones = {i for path in paths for i in (path.fromZone, path.toZone) if i != -1}
    data = dict(zones={i: dict(prjIndex=i, zone_area=30., zone_ppsm=0.,
                               zone_lighting=0., zone_equipment=0.) for i in zones},
                paths={path.userName: path.toDict() for path in paths})
    monkeypatch.setattr(ea, 'AfnNetwork', lambda model: SimpleNamespace(paths=paths, zones=[]))
    monkeypatch.setattr(ea.EnergyAirflowCoupler, 'buildNetwork', lambda self, network: data)
    monkeypatch.setattr(ea, 'calculate_model_radiation', lambda *args, **kwargs: None)
    monkeypatch.setattr(ea, 'write_radiation_geometry', lambda *args, **kwargs: str(scene))
    return ea.EnergyAirflowCoupler(SimpleNamespace(spaceList=[], voidList=[]), None, sky)


def test_only_unobstructed_exterior_glass_admits_direct_sky(monkeypatch):
    def trace(rays, **kwargs):
        # Only the opening at x=4 is shaded. A hit returns a reflected ray.
        return [ray if ray.origin.x == 4. else None for ray in rays]

    monkeypatch.setattr(ea, 'ray_test', trace)
    paths = [_opening('clear', 0., 1, [0, 0, 1]),
             _opening('shaded', 4., -1, [0, 0, 1], source=2),
             _opening('interior', 8., 2, [0, 0, 1], source=1),
             _opening('leak', 12., 2, [0, 0, 1], kind='leakage')]
    c = _couple(monkeypatch, paths, -1)
    assert c.pathRadIntensity['clear'][11] == pytest.approx(500.)
    assert c.pathRadIntensity['shaded'][11] == c.pathRadIntensity['leak'][11] == 0.
    zones = c.updateHeatLoad(11)['zones']
    assert zones[1]['zone_transmitted_solar_w'] == pytest.approx(500 * 2 * .4)
    assert zones[2]['zone_transmitted_solar_w'] == 0.
    assert c.updateHeatLoad(12)['zones'][1]['heatLoad'] == 0.


def test_normal_uses_outward_sign_and_actual_glazing_tilt(monkeypatch):
    monkeypatch.setattr(ea, 'ray_test', lambda rays, **kwargs: [None] * len(rays))
    paths = [_opening('tilted', 0., -1, [0, -3, -4], [0, 1, 0], source=1),
             _opening('back', 4., 2, [0, 3, 4], [0, -1, 0]),
             _opening('skylight', 8., 3, [0, 0, -1], [0, 0, 1], kind='skylight')]
    c = _couple(monkeypatch, paths, -1)
    zones = c.updateHeatLoad(11)['zones']
    assert zones[1]['zone_transmitted_solar_w'] == pytest.approx(500 * .8 * 2 * .4)
    assert zones[2]['zone_transmitted_solar_w'] == 0.
    assert zones[3]['zone_transmitted_solar_w'] == pytest.approx(500 * 2 * .4)
    np.testing.assert_array_equal(paths[0].geometry.normal.array, [0, -3, -4])


@pytest.mark.slow
def test_native_coupled_solar_distinguishes_window_plane_and_shade(monkeypatch, tmp_path):
    def panel(name, y, left, right):
        return (f'f,0,{name}\nfn,0,1,0\nfv,{left},{y},0\nfv,{left},{y},3\n'
                f'fv,{right},{y},3\nfv,{right},{y},0\n;\n')

    scene = tmp_path / 'shade.geo'
    scene.write_text(panel('window', 0, -1, 13) + panel('shade', 1, 3, 5), encoding='ascii')
    paths = [_opening('clear', 0., 1, [0, 1, 0], [0, 1, 0]),
             _opening('shaded', 4., 2, [0, 1, 0], [0, 1, 0]),
             _opening('reversed', 8., 3, [0, -1, 0], [0, 1, 0]),
             _opening('back', 12., 4, [0, 1, 0], [0, -1, 0])]
    c = _couple(monkeypatch, paths, 0, scene)
    zones = c.updateHeatLoad(11)['zones']
    direction = ea.Vector(c.skySeries[11].positions[0]).unit()
    rays = [ea.Ray([p.position_x, 0., 1.], direction) for p in paths]
    hits = ea.ray_test(rays, geo_path=str(scene))
    assert [hit is None for hit in hits] == [True, False, True, True]
    expected = 500 * direction.y * 2 * .4
    assert expected > 390.
    for i, watts in enumerate((expected, 0., expected, 0.), 1):
        assert zones[i]['zone_transmitted_solar_w'] == pytest.approx(watts)
