"""CLI safety regressions for source preservation and malformed configuration."""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from sensors import batch_sonar_image_detector as batch


def make_image(path, value=80):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((20, 8), value, np.uint8))
    return path.read_bytes()


def geometry():
    return dict(n_ranges=20, n_beams=8, range_resolution_m=1 / 19,
                range_m=1.0, min_range_m=0.0,
                beam_angles_deg=np.linspace(65, -65, 8).tolist(), cartesian_fov_deg=130)


@pytest.mark.parametrize('max_images', [0, 1])
def test_all_sources_are_protected_before_any_directory_output(tmp_path, capsys, max_images):
    source = tmp_path / 'processed_raw'
    jpg, png = source / 'sonar_0.jpg', source / 'sonar_0.png'
    originals = {jpg: make_image(jpg, 80), png: make_image(png, 150)}
    result = batch.main([str(source), '--ext', 'jpg', 'png', '--max-images', str(max_images),
                         '--output-dir', str(tmp_path)])
    assert result != 0
    assert 'overwrite a source input' in capsys.readouterr().err
    assert all(path.read_bytes() == content for path, content in originals.items())
    assert not (tmp_path / 'original_fan').exists()
    assert not (tmp_path / 'summary.json').exists()


def test_distinct_extensions_cannot_silently_share_derived_names(tmp_path, capsys):
    source, output = tmp_path / 'source', tmp_path / 'derived'
    make_image(source / 'sonar_0.jpg')
    make_image(source / 'sonar_0.png')
    result = batch.main([str(source), '--ext', 'jpg', 'png', '--output-dir', str(output)])
    assert result != 0
    assert 'duplicate output path' in capsys.readouterr().err
    assert not output.exists()


def test_geometry_file_is_reserved_before_image_writes(tmp_path, capsys):
    source, output = tmp_path / 'sonar_0.jpg', tmp_path / 'derived'
    make_image(source)
    config = output / 'geometry' / 'sonar_0.json'
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps(geometry()))
    original = config.read_bytes()
    result = batch.main([str(source), '--geometry-file', str(config), '--output-dir', str(output)])
    assert result != 0
    assert 'overwrite a source input' in capsys.readouterr().err
    assert config.read_bytes() == original
    assert not (output / 'processed_raw').exists()


def test_preprocess_file_cannot_be_replaced_by_summary(tmp_path, capsys):
    source, output = tmp_path / 'sonar_0.jpg', tmp_path / 'derived'
    make_image(source)
    output.mkdir()
    config = output / 'summary.json'
    config.write_text(json.dumps(dict(enabled=True, denoise_method='none')))
    original = config.read_bytes()
    result = batch.main([str(source), '--preprocess-config', str(config), '--output-dir', str(output)])
    assert result != 0
    assert 'overwrite a source input' in capsys.readouterr().err
    assert config.read_bytes() == original
    assert not (output / 'processed_raw').exists()


def test_bag_frame_plan_protects_geometry_before_any_frame_write(tmp_path, monkeypatch, capsys):
    source, output = tmp_path / 'source.bag', tmp_path / 'derived'
    source.write_bytes(b'bag source must remain untouched')
    config = output / 'geometry' / 'sonar_000000.json'
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps(geometry()))
    original = config.read_bytes()
    frame = dict(name='sonar_000000', image=np.full((20, 8), 80, np.uint8),
                 metadata=None, source={'path': str(source)})
    monkeypatch.setattr(batch, 'iter_bag_frames', lambda *args: iter([frame]))
    result = batch.main([str(source), '--geometry-file', str(config), '--output-dir', str(output)])
    assert result != 0
    assert 'overwrite a source input' in capsys.readouterr().err
    assert config.read_bytes() == original
    assert source.read_bytes() == b'bag source must remain untouched'
    assert not (output / 'processed_raw').exists()


@pytest.mark.parametrize('option', ['--geometry-file', '--preprocess-config-file'])
def test_malformed_yaml_cli_fails_cleanly_without_outputs(tmp_path, option):
    source, output = tmp_path / 'sonar_0.jpg', tmp_path / 'derived'
    make_image(source)
    config = tmp_path / 'invalid.yaml'
    config.write_text('enabled: [\n')
    result = subprocess.run([sys.executable, str(SCRIPTS / 'sensors' / 'batch_sonar_image_detector.py'),
                             str(source), option, str(config), '--output-dir', str(output)],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert '[batch_sonar] ERROR: invalid' in result.stderr
    assert 'Traceback' not in result.stderr
    assert not output.exists()
