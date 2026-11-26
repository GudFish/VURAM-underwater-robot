"""Reference persistence, failed calibration preservation and pressure sampling."""
import math
from unittest.mock import patch

import pytest
from dvl_odometry.pressure_calibration import SurfaceSampler, load_calibration, save_calibration


def test_sample_mean_uncertainty_and_atomic_overwrite(tmp_path):
    path = tmp_path/'config'/'pressure.yaml'
    for base in (101000., 100000.):
        samples = SurfaceSampler(count=3)
        for i, delta in enumerate((-10., 0., 10.)):
            assert samples.add(100.+i*.1, base+delta, 10000.) == (i == 2)
        result = samples.result()
        assert result['sample_std_pa'] == pytest.approx(10.)
        assert result['surface_pressure_variance'] == pytest.approx(10000./3)
        save_calibration(path, result)
        assert load_calibration(str(path))['surface_pressure'] == base
    assert not list(path.parent.glob('.*.yaml.*'))


@pytest.mark.parametrize('content', ['', '[]', 'surface_pressure: 101325',
                                    'units: Pa\nsurface_pressure: null',
                                    'units: hPa\nsurface_pressure: 1013.25',
                                    'units: Pa\nsurface_pressure: .nan',
                                    'units: Pa\nsurface_pressure: true',
                                    'units: Pa\nsurface_pressure: -2',
                                    'units: Pa\nsurface_pressure: 100000\nsurface_pressure_variance: -1',
                                    'invalid: [yaml'])
def test_invalid_or_unmeasured_file_rejected(tmp_path, content):
    path = tmp_path/'pressure.yaml'
    path.write_text(content)
    with pytest.raises(ValueError, match='calibrate_pressure.py'):
        load_calibration(str(path))


def test_failed_save_leaves_existing_measurement_intact(tmp_path):
    path = tmp_path/'pressure.yaml'
    saved = dict(units='Pa', surface_pressure=101111.)
    save_calibration(path, saved)
    with pytest.raises(ValueError):
        save_calibration(path, dict(units='Pa', surface_pressure=0.))
    assert load_calibration(str(path)) == saved
    with patch('dvl_odometry.pressure_calibration.os.replace', side_effect=OSError('disk error')):
        with pytest.raises(OSError):
            save_calibration(path, dict(units='Pa', surface_pressure=100000.))
    assert load_calibration(str(path)) == saved
    assert not list(tmp_path.glob('.*.yaml.*'))


def test_duplicate_timestamps_and_gaps_do_not_complete_calibration():
    sampler = SurfaceSampler(count=3)
    assert not sampler.add(10., 100000.)
    for stamp in (10., 9., 10.):
        assert not sampler.add(stamp, 100000.)
    assert len(sampler.samples) == 1
    assert not sampler.add(12., 100001.)
    assert len(sampler.samples) == 1
    with pytest.raises(ValueError, match='not enough'):
        sampler.result()


def test_unstable_surface_samples_cannot_generate_result():
    sampler = SurfaceSampler(count=3, max_std=100.)
    for i, value in enumerate((100000., 101000., 102000.)):
        sampler.add(10.+i*.1, value)
    with pytest.raises(ValueError, match='unstable'):
        sampler.result()


@pytest.mark.parametrize('pressure,variance', [(0., 0.), (-1., 0.), (math.nan, 0.),
                                             (math.inf, 0.), (100000., -1.), (100000., math.nan)])
def test_bad_samples_do_not_mutate_calibration(pressure, variance):
    sampler = SurfaceSampler(count=3)
    with pytest.raises(ValueError):
        sampler.add(1., pressure, variance)
    assert sampler.samples == []


def test_launch_reads_saved_reference_and_never_starts_calibration():
    import roslaunch
    import rospkg
    from pathlib import Path
    package = Path(rospkg.RosPack().get_path('dvl_odometry'))
    for args, expected in [([], str(package/'config'/'pressure_calibration.yaml')),
                           (['pressure_calibration_file:=/tmp/measured_surface.yaml'],
                            '/tmp/measured_surface.yaml')]:
        config = roslaunch.config.ROSLaunchConfig()
        roslaunch.xmlloader.XmlLoader().load(str(package/'launch'/'dvl_odometry.launch'),
                                            config, argv=args, verbose=False)
        assert config.params['/dvl_odometry_node/pressure_calibration_file'].value == expected
        assert config.params['/dvl_odometry_node/surface_pressure'].value == 0.
        assert not any(node.type == 'calibrate_pressure.py' for node in config.nodes)
