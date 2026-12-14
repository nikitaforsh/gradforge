from ...core.tensor import Tensor
from .loss import Loss


class MSE(Loss):
    def __init__(self):
        super().__init__()
    
    def __call__(self, pred: Tensor, y: Tensor) -> Tensor:
        error: Tensor = y - pred
        return error ** 2
