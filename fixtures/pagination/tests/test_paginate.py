import pytest

from paginate import page_count, paginate

ITEMS = list(range(10))


def test_first_page():
    assert paginate(ITEMS, 1, 3) == [0, 1, 2]


def test_middle_page():
    assert paginate(ITEMS, 2, 3) == [3, 4, 5]


def test_last_page_is_short():
    assert paginate(ITEMS, 4, 3) == [9]


def test_page_past_the_end_is_empty():
    assert paginate(ITEMS, 99, 3) == []


def test_rejects_a_zero_page():
    with pytest.raises(ValueError):
        paginate(ITEMS, 0, 3)


def test_page_count_when_it_divides_evenly():
    assert page_count(ITEMS, 5) == 2


def test_page_count_includes_the_partial_last_page():
    # 10 items at 3 per page is 4 pages: three full and one with a single item.
    # Reporting 3 hides the last item from anyone paging through the results.
    assert page_count(ITEMS, 3) == 4
