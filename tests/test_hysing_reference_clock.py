import numpy as np
import pytest

from scripts.verify_hysing_case2_perimeter_observers import terminal_circularity


def test_terminal_shape_clock_can_fall_between_rows_before_table_end():
    table = np.array([[2.9, 1., .52], [3.1, 1., .50], [4., 1., .44]])
    assert terminal_circularity(table) == pytest.approx(.51)
    assert terminal_circularity(table, 3.1) == pytest.approx(.50)
    with pytest.raises(ValueError):
        terminal_circularity(table, 4.1)
