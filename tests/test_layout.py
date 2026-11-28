import itertools

import pytest

from core.layout import plan_grid

CHROME = (2, 41)        # LDPlayer 14: 1 px border each side, 40 px title bar + 1 px
ASPECT = 16 / 9


def _overlap(a, b):
    return a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h


@pytest.mark.parametrize("area", [(0, 0, 3440, 1440), (0, 0, 1920, 1080), (0, 0, 2560, 1440),
                                  (0, 0, 1920, 1040), (-1920, 356, 1920, 1080), (0, 0, 1080, 1920)])
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_grid_fits_and_does_not_overlap(area, n):
    cells = plan_grid(n, area, CHROME, ASPECT)
    left, top, w, h = area
    assert len(cells) == n
    for c in cells:
        assert left <= c.x and c.x + c.w <= left + w
        assert top <= c.y and c.y + c.h <= top + h
        view_w, view_h = c.w - CHROME[0], c.h - CHROME[1]
        assert abs(view_w / view_h - ASPECT) < 0.01
    for a, b in itertools.combinations(cells, 2):
        assert not _overlap(a, b)


def test_ultrawide_picks_2x2():
    cells = plan_grid(4, (0, 0, 3440, 1440), CHROME, ASPECT)
    assert {c.y for c in cells} == {0, 720}
    assert cells[0].w == 1209 and cells[0].h == 720


def test_forced_single_row_and_gap():
    cells = plan_grid(4, (0, 0, 3440, 1440), CHROME, ASPECT, columns=4, gap=8)
    assert len({c.y for c in cells}) == 1
    assert cells[1].x - (cells[0].x + cells[0].w) == 8
