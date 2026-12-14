from gradforge.autograd.standard_engine import StandardEngine
from gradforge.core.tensor import Tensor
from gradforge.optimizers import SGD
from gradforge.training.layers import Linear
from gradforge.training.layers.sigmoid import Sigmoid
from gradforge.training.loss import BinaryCrossentropy
from gradforge.training.models import Sequential


def test_binary():
    x = Tensor([[-4], [5]])
    engine = StandardEngine()
    optimizer = SGD(learning_rate=0.01)
    model = Sequential(
        Linear(1, 1),
        Sigmoid(),
        loss=BinaryCrossentropy()
    )

    for e in range(100):
        loss = model.calculate_loss(x, Tensor([[0], [1]]))

        optimizer.zero_grad(model.params)
        engine.backward(loss)
        optimizer.step(model.params)

    print(model.predict(Tensor([[-2], [3]])))

    #assert any(pred.data) == True
if __name__ == "__main__":
    test_binary()

