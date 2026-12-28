"""Approximate tracks of a time-lapse (T1c): detection, linking without gap closing, colours by time."""

import numpy as np

from microscope_sim.display import TIME_COLOURS_RGB, draw_tracks
from microscope_sim.tracking import Track, detect_spots_px, find_tracks, link_tracks

SIZE_PX = 64
OFFSET_ADU, SPOT_ADU = 100.0, 400.0


def _frames(paths_px, n_frames, seed=0, missing=()):
    """Gaussian spots (sigma 1.2 px) on a noisy offset; paths_px[s](k) -> (row, col) or None (absent)."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:SIZE_PX, 0:SIZE_PX]
    frames = []
    for k in range(n_frames):
        image = np.full((SIZE_PX, SIZE_PX), OFFSET_ADU)
        for s, path in enumerate(paths_px):
            if (s, k) not in missing:
                r, c = path(k)
                image += SPOT_ADU * np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / (2 * 1.2 ** 2))
        frames.append(rng.poisson(image))
    return np.array(frames, dtype=np.uint16)


def test_a_moving_spot_is_found_and_followed_as_one_track():
    frames = _frames([lambda k: (20.0 + 0.8 * k, 15.0 + 1.1 * k)], 10)
    tracks = find_tracks(frames, pixel_size_um=0.5)  # 1 um = 2 px; steps 1.4 px
    assert len(tracks) == 1 and tracks[0].start_frame == 0 and len(tracks[0].positions_px) == 10
    truth = np.array([(20.0 + 0.8 * k, 15.0 + 1.1 * k) for k in range(10)])
    assert np.abs(tracks[0].positions_px - truth).max() < 0.5  # sub-pixel centroids


def test_pure_camera_noise_gives_no_spots():
    assert len(detect_spots_px(_frames([], 1)[0])) == 0


def test_a_spot_lost_for_one_frame_is_not_linked_to_its_reappearance():
    frames = _frames([lambda k: (32.0, 20.0 + 0.5 * k)], 10, missing={(0, 4)})
    tracks = sorted(find_tracks(frames, pixel_size_um=0.5), key=lambda t: t.start_frame)
    assert [(t.start_frame, len(t.positions_px)) for t in tracks] == [(0, 4), (5, 5)]


def test_a_jump_longer_than_the_limit_breaks_the_track_and_short_tracks_are_dropped():
    spots = [np.array([[10.0, 10.0]], np.float32)] * 3 + [np.array([[10.0, 14.0]], np.float32)] * 2
    tracks = link_tracks(spots, max_jump_px=2.0, min_frames=3)
    assert [(t.start_frame, len(t.positions_px)) for t in tracks] == [(0, 3)]  # the 2-frame rest is dropped


def test_crossing_paths_link_each_spot_to_its_nearest_neighbour():
    spots = [np.array([[10.0, 10.0], [10.0, 30.0]], np.float32), np.array([[10.0, 29.0], [10.0, 11.0]], np.float32)]
    tracks = link_tracks(spots, max_jump_px=5.0, min_frames=2)
    assert sorted(tuple(t.positions_px[-1]) for t in tracks) == [(10.0, 11.0), (10.0, 29.0)]
    assert all(abs(t.positions_px[1, 1] - t.positions_px[0, 1]) == 1.0 for t in tracks)


def test_tracks_are_coloured_by_the_time_of_the_frame_on_one_scale():
    times_s = np.linspace(0.0, 4.0, 5)
    early = Track(0, np.array([[5.0, 2.0], [5.0, 12.0]], np.float32))
    late = Track(2, np.array([[15.0, 2.0], [15.0, 12.0]], np.float32))  # starts halfway: t = 2 s of 4 s
    rgb = draw_tracks(np.zeros((20, 20, 3), np.uint8), [early, late], times_s)
    assert np.allclose(rgb[5, 6] / 255.0, TIME_COLOURS_RGB[0], atol=0.01)  # t = 0: blue
    assert np.allclose(rgb[15, 6] / 255.0, TIME_COLOURS_RGB[1], atol=0.01)  # halfway: the middle colour
    assert rgb[10].max() == 0  # nothing drawn between the tracks


def test_tracks_over_a_frame_are_half_transparent_so_the_spots_stay_visible():
    base = np.full((20, 20, 3), 200, np.uint8)  # a bright spot everywhere
    track = Track(0, np.array([[5.0, 2.0], [5.0, 12.0]], np.float32))
    rgb = draw_tracks(base, [track], np.linspace(0.0, 1.0, 2), opacity=0.5)
    blue = np.round(255 * np.array(TIME_COLOURS_RGB[0]))
    assert np.allclose(rgb[5, 6], (200 + blue) / 2, atol=1)  # half spot, half track colour
    assert (rgb[10] == 200).all()  # elsewhere the frame is unchanged
