import numpy as np

from tiny_splat.raster import TILE, bin_gaussians, tile_grid, tile_pixels, tile_rects


def test_grid_rounds_up():
    assert tile_grid(100, 100) == (7, 7)
    assert tile_grid(16, 17) == (1, 2)


def test_rect_inside_one_tile():
    x0, y0, x1, y1 = tile_rects(np.array([[24.0, 8.0]]), np.array([3]), 64, 64)
    assert (x0[0], x1[0], y0[0], y1[0]) == (1, 2, 0, 1)


def test_rect_straddling_tiles():
    # center on the corner of four tiles
    x0, y0, x1, y1 = tile_rects(np.array([[32.0, 32.0]]), np.array([2]), 64, 64)
    assert (x0[0], x1[0], y0[0], y1[0]) == (1, 3, 1, 3)


def test_rect_off_screen_and_clamped():
    m = np.array([[-50.0, 10.0], [200.0, 10.0], [5.0, 5.0]])
    x0, y0, x1, y1 = tile_rects(m, np.array([10, 10, 100]), 64, 48)
    assert x1[0] - x0[0] == 0          # fully left of the image
    assert x1[1] - x0[1] == 0          # fully right
    assert (x0[2], x1[2], y0[2], y1[2]) == (0, 4, 0, 3)   # clamped to the grid


def test_binning_sorts_by_depth_and_skips_invisible():
    mean2d = np.array([[8.0, 8.0], [8.0, 8.0], [8.0, 8.0], [40.0, 8.0], [8.0, 8.0], [-99, -99]])
    radius = np.array([2, 2, 2, 2, 2, 2])
    depth = np.array([3.0, 1.0, 2.0, 1.0, 0.5, 1.0])
    visible = np.array([True, True, True, True, False, True])
    order, starts = bin_gaussians(mean2d, radius, depth, visible, 48, 16)
    assert len(starts) == 4
    assert order[starts[0]:starts[1]].tolist() == [1, 2, 0]   # front to back
    assert order[starts[1]:starts[2]].tolist() == []
    assert order[starts[2]:starts[3]].tolist() == [3]


def test_binning_multi_tile_counts():
    order, starts = bin_gaussians(np.array([[16.0, 16.0]]), np.array([20]), np.array([1.0]),
                                  np.array([True]), 64, 64)
    assert len(order) == 9  # x and y tiles 0..2 when the radius spans 3 tiles each way
    assert np.diff(starts).max() == 1


def test_binning_empty():
    order, starts = bin_gaussians(np.zeros((2, 2)), np.zeros(2, int), np.ones(2),
                                  np.zeros(2, bool), 32, 32)
    assert len(order) == 0 and (starts == 0).all()


def test_edge_tile_pixels():
    pix, flat = tile_pixels(6, 100, 100)  # last tile of the first row: 4 columns wide
    assert pix.shape == (4 * TILE, 2)
    assert pix[:, 0].min() == 96.5 and pix[:, 0].max() == 99.5
    corner, cflat = tile_pixels(48, 100, 100)
    assert corner.shape == (16, 2) and cflat.max() == 100 * 100 - 1
