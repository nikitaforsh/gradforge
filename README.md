<div align="center">

# GradForge

### A small NumPy-first library for building and inspecting machine-learning models.

[![PyPI](https://img.shields.io/pypi/v/gradforge.svg?style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/gradforge/)
[![Python](https://img.shields.io/pypi/pyversions/gradforge.svg?style=for-the-badge&logo=python&logoColor=white)](https://pypi.org/project/gradforge/)
[![License](https://img.shields.io/github/license/nikitaforsh/gradforge?style=for-the-badge)](LICENSE.txt)
[![Tests](https://img.shields.io/github/actions/workflow/status/nikitaforsh/gradforge/pytest_ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=tests)](https://github.com/nikitaforsh/gradforge/actions/workflows/pytest_ci.yml)

[Quick start](#quick-start) · [API](#core-api) · [Examples](#examples) · [Roadmap](#roadmap)

</div>

---

## About

GradForge provides tensors, automatic differentiation, layers, losses, and optimizers for small machine-learning projects. Its Python API keeps the training steps visible, so you can inspect how predictions, gradients, and parameter updates are calculated.

- Tensor-based automatic differentiation
- Layers including `Linear` and `Sigmoid`
- Sequential models and configurable losses
- `StandardEngine`, `SGD`, MSE, and binary cross-entropy
- NumPy backend, with optional CUDA support
- Metrics, preprocessing, and callbacks

> [!NOTE]
> GradForge is an active research and learning project. APIs may change.

## Install

Requires Python 3.11 or newer.

```bash
pip install gradforge
```

For the optional CUDA extra:

```bash
pip install "gradforge[cuda]"
```

To install from source:

```bash
git clone https://github.com/nikitaforsh/gradforge.git
cd gradforge
python -m pip install -e .
```

## Quick start

This example trains a linear model to fit `y = 2x`:

```python
from gradforge.autograd import StandardEngine
from gradforge.core import Tensor
from gradforge.optimizers import SGD
from gradforge.backend import BackendManager, NumpyBackend
from gradforge.training.layers import Linear
from gradforge.training.loss import MSE
from gradforge.training.models import Sequential

BackendManager.set_backend(NumpyBackend())

x = Tensor([[4], [8], [9]])
y = Tensor([[8], [16], [18]])

model = Sequential(
    Linear(1, 1),
    loss=MSE(),
)
engine = StandardEngine()
optimizer = SGD(learning_rate=1e-3)

for epoch in range(10_000):
    loss = model.calculate_loss(x, y)
    optimizer.zero_grad(model.params)
    engine.backward(loss)
    optimizer.step(model.params)

predictions = model.predict(Tensor([[40], [60], [100]])).data
print(predictions)
```

The predictions should be close to:

```text
[[80], [120], [200]]
```

The training loop has four steps: calculate the loss, clear old gradients, backpropagate, and update the parameters.

## Core API

| Component | Purpose | Import |
|---|---|---|
| `Tensor` | Stores data and autograd graph information | `from gradforge.core import Tensor` |
| `Linear` | Fully connected layer | `from gradforge.training.layers import Linear` |
| `Sigmoid` | Sigmoid activation layer | `from gradforge.training.layers import Sigmoid` |
| `Sequential` | Applies layers in order and evaluates a loss | `from gradforge.training.models import Sequential` |
| `MSE` | Mean squared error loss | `from gradforge.training.loss import MSE` |
| `BinaryCrossentropy` | Binary classification loss | `from gradforge.training.loss import BinaryCrossentropy` |
| `StandardEngine` | Backpropagates gradients through the graph | `from gradforge.autograd import StandardEngine` |
| `SGD` | Stochastic gradient descent | `from gradforge.optimizers import SGD` |
| `NumpyBackend` | CPU/NumPy backend | `from gradforge.backend import NumpyBackend` |
| `metrics` | MSE, RMSE, and MAE functions | `from gradforge.metrics import metrics` |
| `preprocessing` | Normalize and denormalize arrays | `from gradforge.data.preprocessing import preprocessing` |

## Examples

### Build a model

```python
from gradforge.training.layers import Linear, Sigmoid
from gradforge.training.loss import BinaryCrossentropy
from gradforge.training.models import Sequential

model = Sequential(
    Linear(2, 8),
    Sigmoid(),
    Linear(8, 1),
    Sigmoid(),
    loss=BinaryCrossentropy(),
)

print(model.params)
```

### Calculate metrics

```python
from gradforge.metrics import metrics

mse = metrics.mse([8, 16, 18], [7.8, 15.9, 18.2])
rmse = metrics.rmse([8, 16, 18], [7.8, 15.9, 18.2])
mae = metrics.mae([8, 16, 18], [7.8, 15.9, 18.2])
```

## Roadmap

Some parts of the library are still in development. `Trainer`, `Adam`, and the base `Model` have TODOs. Callback support and some activation and backend methods are also incomplete.

- [ ] Complete `Trainer`
- [ ] Implement `Adam`
- [ ] Finish callback integration
- [ ] Add activation and backend support
- [ ] Add training and preprocessing examples
- [ ] Expand tests and documentation

## Contributing

Issues and pull requests are welcome. Add or update tests for changes and run the relevant test suite.

Join the project community on Telegram: [Insane Machines](https://t.me/insane_machines)

## License

GradForge is available under the [MIT License](LICENSE.txt).
