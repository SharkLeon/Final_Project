def parse_box(line):
    values = list(map(float, line.split()))
    if len(values) == 5:
        return values
    x, y = values[1::2], values[2::2]
    return (
        values[0],
        (max(x) + min(x)) / 2,
        (max(y) + min(y)) / 2,
        max(x) - min(x),
        max(y) - min(y),
    )
