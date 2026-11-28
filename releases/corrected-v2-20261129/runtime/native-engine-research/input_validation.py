"""Transport-independent structural input validation."""
def integer(value, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f'Expected integer in [{low}, {high}]')
    return value
