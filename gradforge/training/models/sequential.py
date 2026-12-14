from ...core.tensor import Tensor
from ..layers.layer import Layer
from ..loss.loss import Loss


class Sequential:
    def __init__(self, *layers: list[Layer], loss: Loss):
        self.layers: list[Layer] = layers
        self.loss                = loss
    
    def predict(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def calculate_loss(self, X: Tensor, y: Tensor):
        predict = self.predict(X)
        loss = self.loss(predict, y)
        return loss

    @property
    def params(self):
        for layer in self.layers:
            yield from layer.params