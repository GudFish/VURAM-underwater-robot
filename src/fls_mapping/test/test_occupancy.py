import unittest

import numpy as np

from fls_mapping.occupancy import BeamEvidence, EchoDetector, RollingGrid, raw_geometry


def detector():
    return EchoDetector({'row_background_enabled': False, 'denoise_method': 'median'}, {
        'min_intensity': 65, 'min_prominence': 30, 'background_window_m': 0.55,
        'free_guard_m': 0.35, 'free_enabled': True,
    })


def grid(size):
    return RollingGrid(0.1, size, {
        'hit_log_odds': 0.95, 'miss_log_odds': -0.30,
        'occupied_threshold': 1.25, 'free_threshold': -0.85,
        'occupied_timeout': 15., 'free_timeout': 6., 'no_return_confirm_frames': 6,
    })


def cell_at(grid, x, y):
    i, j = np.floor((np.array([x, y]) - grid.origin_xy) / grid.resolution).astype(int)
    return grid.values()[j, i]


class MappingTest(unittest.TestCase):
    def test_device_axes_follow_the_published_pixels(self):
        original = np.arange(12, dtype=np.uint8).reshape(3, 4)
        published = original[::-1, ::-1]
        raw, geometry = raw_geometry(published, {
            'backend': 'device',
            'range_resolution_m': 0.1,
            'range_m': 0.2,
            'beam_angles_deg': [60, 20, -20, -60],
            'cartesian_fov_deg': -120,
            'valid_beam_mask': [True, True, False, True],
            'flip_horizontal': True,
            'flip_vertical': True,
        }, bearing_sign=1)
        np.testing.assert_array_equal(raw, original[:, ::-1])
        self.assertEqual(geometry['beam_angles_deg'], [-60, -20, 20, 60])
        self.assertEqual(geometry['valid_beam_mask'], [True, False, True, True])

    def test_preprocessing_preserves_a_wide_return_and_ignores_background(self):
        raw = np.full((120, 32), 25, dtype=np.uint8)
        raw[60:66, :] = 200
        raw, geometry = raw_geometry(raw, {
            'range_resolution_m': 0.02,
            'range_m': 2.38,
            'min_range_m': 0.2,
            'beam_angles_deg': np.linspace(-65, 65, 32),
        }, bearing_sign=1)
        echo_detector = detector()
        evidence = echo_detector.detect(raw, geometry, spread=0.95)
        np.testing.assert_allclose(evidence.hit_ranges, 1.2)
        self.assertTrue(np.all((0.2 < evidence.return_free_ends) &
                               (evidence.return_free_ends < evidence.hit_ranges)))
        self.assertFalse(evidence.no_return_ends.any())
        empty = echo_detector.detect(np.full_like(raw, 25), geometry, spread=0.95)
        self.assertTrue(np.isnan(empty.hit_ranges).all())
        np.testing.assert_allclose(empty.no_return_ends, 2.38)

    def test_no_return_stops_at_sampled_range_and_respects_mask_and_echo_edges(self):
        raw = np.full((101, 9), 25, dtype=np.uint8)
        raw[35:41, 3:6] = 200
        raw, geometry = raw_geometry(raw, {
            'range_resolution_m': 0.1,
            'range_m': 15,
            'min_range_m': 0.2,
            'beam_angles_deg': np.linspace(-65, 65, 9),
            'valid_beam_mask': [False, True, True, True, True, True, True, True, True],
        }, bearing_sign=1)
        evidence = detector().detect(raw, geometry, spread=0.95)
        self.assertEqual(evidence.observed_range, 10)
        np.testing.assert_array_equal(evidence.no_return_ends, [0, 10, 0, 0, 0, 0, 0, 10, 10])

    def test_six_distinct_empty_scans_clear_to_fifteen_metres(self):
        occupancy = grid(24.)
        raw, geometry = raw_geometry(np.full((751, 512), 25, dtype=np.uint8), {
            'range_resolution_m': 0.02,
            'range_m': 15,
            'min_range_m': 0.2,
            'beam_angles_deg': np.linspace(-65, 65, 512),
        }, bearing_sign=1)
        empty = detector().detect(raw, geometry, spread=0.95)
        angles = np.radians(geometry['beam_angles_deg'])
        for ping in range(1, 7):
            occupancy.integrate(ping / 10., np.zeros(2), np.eye(4), angles, empty, min_range=0.2)
            self.assertEqual(cell_at(occupancy, 14.85, 0.05), -1 if ping < 6 else 0)
        self.assertEqual(cell_at(occupancy, 15.25, 0.05), -1)
        self.assertEqual(cell_at(occupancy, -2.05, 0.05), -1)
        self.assertEqual(cell_at(occupancy, 0.05, 0.05), -1)
        self.assertEqual(cell_at(occupancy, 8.05, -3.05), 0)
        occupancy.ensure_range(30.)
        self.assertEqual(cell_at(occupancy, 14.85, 0.05), 0)
        self.assertEqual(cell_at(occupancy, 29.85, 0.05), -1)

    def test_echo_breaks_the_no_return_streak_and_can_reoccupy_free_cells(self):
        occupancy = grid(24.)
        angles = np.zeros(3)
        empty = BeamEvidence(np.full(3, np.nan), np.zeros(3), np.full(3, 10.), 10.)
        wall = BeamEvidence(np.full(3, 4.05), np.full(3, 3.5), np.zeros(3), 10.)
        for ping in range(1, 15):
            evidence = wall if ping in (6, 13, 14) else empty
            occupancy.integrate(ping / 10., np.zeros(2), np.eye(4), angles, evidence, min_range=0.2)
            if ping <= 11:
                self.assertEqual(cell_at(occupancy, 8.05, 0.05), -1)
        self.assertEqual(cell_at(occupancy, 8.05, 0.05), 0)
        self.assertEqual(cell_at(occupancy, 4.05, 0.05), 100)
        occupancy.integrate(1.5, np.zeros(2), np.eye(4), angles, empty, min_range=0.2)
        self.assertEqual(cell_at(occupancy, 4.05, 0.05), 100)

        occupancy.clear()
        for ping in range(6):
            occupancy.integrate(2 + ping / 10., np.zeros(2), np.eye(4), angles, wall, min_range=0.2)
        self.assertEqual(cell_at(occupancy, 3.05, 0.05), 0)
        self.assertEqual(cell_at(occupancy, 4.05, 0.05), 100)
        self.assertEqual(cell_at(occupancy, 8.05, 0.05), -1)

    def test_evidence_is_counted_once_and_retains_world_position_on_roll(self):
        occupancy = grid(8.)
        evidence = BeamEvidence(np.full(32, 2.05), np.full(32, 1.5), np.zeros(32), 2.05)
        for stamp in (1., 2., 3.):
            occupancy.integrate(stamp, np.zeros(2), np.eye(4), np.zeros(32), evidence, min_range=0.2)
            self.assertEqual(cell_at(occupancy, 2.05, 0.05), -1 if stamp == 1. else 100)
        self.assertEqual(cell_at(occupancy, 0.85, 0.05), 0)
        self.assertEqual(cell_at(occupancy, 2.65, 0.05), -1)
        occupancy.recenter([0.51, -0.51])
        self.assertEqual(cell_at(occupancy, 2.05, 0.05), 100)
        occupancy.expire(9.)
        self.assertEqual(cell_at(occupancy, 0.85, 0.05), -1)
        self.assertEqual(cell_at(occupancy, 2.05, 0.05), 100)
        occupancy.expire(18.)
        self.assertEqual(cell_at(occupancy, 2.05, 0.05), -1)
