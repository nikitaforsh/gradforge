# TODO: Create model abstraction

class Model:
    __slots__ = ['X', 'layers', 'y']
    def __init__(self, X, y, *layers):
        self.X = X
        self.y = y
        self.layers = layers
