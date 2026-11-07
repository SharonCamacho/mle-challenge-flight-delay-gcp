"""Helper functions for the pipeline control API."""

MIN_MONTH = 1
MAX_MONTH = 12


def parse_str_list(value: str | None) -> list[str] | None:
    """Split a comma-separated query value into a clean list (``None`` if empty)."""
    if value is None:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or None


def parse_month_list(value: str | None) -> list[int] | None:
    """Parse a comma-separated list of months (1-12).

    Raises
    ------
    ValueError
        If any item is not an integer between 1 and 12.
    """
    items = parse_str_list(value)
    if items is None:
        return None
    try:
        months = [int(item) for item in items]
    except ValueError:
        months = []
    if not months or any(not MIN_MONTH <= m <= MAX_MONTH for m in months):
        msg = "mes must be a comma-separated list of integers between 1 and 12"
        raise ValueError(msg)
    return months
