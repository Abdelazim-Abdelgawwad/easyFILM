"""Here, not in the renderer: the window must not load PyMOL to know them."""
SHORT = {"draft": 360, "final": 1080}  # pixels along the shorter side
SHAPES = {"wide": (16, 9), "tall": (9, 16), "square": (1, 1)}  # the first is the default


def film_size(quality, shape="wide"):
    a, b = SHAPES[shape]
    return SHORT[quality] * a // min(a, b), SHORT[quality] * b // min(a, b)


def aspect(shape):
    a, b = SHAPES[shape]
    return a / b


def text_unit(size):
    """What texts and curves are sized by: the height of the film, or in a narrow one a little more than its width."""
    return min(size[1], 1.2 * size[0])
