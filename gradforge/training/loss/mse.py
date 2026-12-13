from ...core.tensor import Tensor
from .loss import Loss


class MSE(Loss):
    def __init__(self):
        super().__init__()
    
    def __call__(self, y: Tensor, y_pred: Tensor) -> Tensor:
        error: Tensor = y - y_pred
        return error ** 2
