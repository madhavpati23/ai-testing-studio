"""Pagination helpers for the results list."""


def paginate(items, page, per_page):
    """Return the slice of `items` on 1-indexed `page`."""
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be 1 or greater")
    start = (page - 1) * per_page
    return items[start:start + per_page]


def page_count(items, per_page):
    """How many pages `items` needs at `per_page` per page."""
    if per_page < 1:
        raise ValueError("per_page must be 1 or greater")
    return len(items) // per_page
