<div align="center">

# GradForge

### Build and understand machine-learning workflows from tensors to gradients.

[![PyPI](https://img.shields.io/pypi/v/gradforge.svg?style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/gradforge/)
[![Python](https://img.shields.io/pypi/pyversions/gradforge.svg?style=for-the-badge&logo=python&logoColor=white)](https://pypi.org/project/gradforge/)
[![License](https://img.shields.io/github/license/nikitaforsh/gradforge?style=for-the-badge)](LICENSE.txt)
[![Tests](https://img.shields.io/github/actions/workflow/status/nikitaforsh/gradforge/pytest_ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=tests)](https://github.com/nikitaforsh/gradforge/actions/workflows/pytest_ci.yml)

**A small, customizable, NumPy-first ML library for learning how models, autograd, losses, and optimizers fit together.**

[Quick start](#quick-start) · [Learning path](#your-first-learning-path) · [API](#core-api) · [Examples](#examples) · [Roadmap](#roadmap)

</div>

---

## Why GradForge?

GradForge is designed as an educational workbench—not a black box. It keeps the pieces visible so you can inspect tensors, compose a model, calculate a loss, backpropagate gradients, and update parameters in plain Python.

- **Tensor-based autograd** for constructing and differentiating expressions
- **Composable layers** such as `Linear` and `Sigmoid`
- **Sequential models** with configurable losses
- **Training primitives** including `StandardEngine`, `SGD`, MSE, and binary cross-entropy
- **NumPy backend** for an approachable CPU workflow
- **Optional CUDA support** through the `cuda` dependency extra
- **Metrics, preprocessing, and callback helpers** for reproducible experiments

> [!NOTE]
> GradForge is an active research and learning project. APIs and behavior may change as the library is developed.

## Install

Requires Python 3.11 or newer.

```bash
pip install gradforge
```

For a CUDA-oriented environment, install the optional extra:

```bash
pip install "gradforge[cuda]"
```

To build from source:

```bash
git clone https://github.com/nikitaforsh/gradforge.git
cd gradforge
python -m pip install -e .
```

## Quick start

Train a linear model to learn the relationship `y = 2x`:

```python
from gradforge.core import Tensor
from gradforge.optimizers import SGD
from gradforge.autograd import StandardEngine
from gradforge.backend import BackendManager, NumpyBackend
from gradforge.training.layers import Linear
from gradforge.training.loss import MSE
from gradforge.training.models import Sequential

# Use NumPy for this CPU example.
BackendManager.set_backend(NumpyBackend())

# Data: y = 2x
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

Expected outputs will be close to:

```text
[[80], [120], [200]]
```

## Your first learning path

A useful GradForge workflow has five steps:

1. **Prepare the data** — create `Tensor` inputs and targets.
2. **Build the model** — connect layers with `Sequential`.
3. **Choose a loss** — use `MSE` for regression or `BinaryCrossentropy` for binary targets.
4. **Train manually** — reset gradients, run backward, then update parameters.
5. **Measure and iterate** — compare predictions with metrics and change the model or learning rate.

```python
loss = model.calculate_loss(x, y)
optimizer.zero_grad(model.params)
engine.backward(loss)
optimizer.step(model.params)
```

This loop is intentionally explicit. You can instrument each step and learn exactly what an ML framework does under the hood.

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
| `SGD` | Stochastic-gradient-descent parameter updates | `from gradforge.optimizers import SGD` |
| `NumpyBackend` | CPU/NumPy backend | `from gradforge.backend import NumpyBackend` |
| `metrics` | MSE, RMSE, and MAE helpers | `from gradforge.metrics import metrics` |
| `preprocessing` | Normalize and denormalize arrays | `from gradforge.data.preprocessing import preprocessing` |

## Examples

### Normalize a dataset

```python
from gradforge.core import Tensor
from gradforge.data.preprocessing import preprocessing

values = Tensor([[1], [2], [3], [4]])
normalized, mean, std = preprocessing.normalize(values.data)
print(normalized)

restored = preprocessing.denormalize(normalized, mean, std)
print(restored)
```

### Build a neural-network-shaped model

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

### Measure predictions

```python
from gradforge.metrics import metrics

# NumPy arrays or backend-compatible arrays are accepted.
mse = metrics.mse([8, 16, 18], [7.8, 15.9, 18.2])
rmse = metrics.rmse([8, 16, 18], [7.8, 15.9, 18.2])
mae = metrics.mae([8, 16, 18], [7.8, 15.9, 18.2])
```

## Build your own workflow

A typical experimental script should keep these concerns separate:

```text
config.py       -> learning rate, epochs, and backend settings
prepare.py      -> data loading, normalization, and splits
model.py        -> layers and loss configuration
train.py        -> gradient reset, backward pass, and optimizer step
evaluate.py     -> metrics and prediction checks
```

Suggested experiments:

- Change the learning rate and compare convergence.
- Add or remove `Linear` layers.
- Compare `MSE` with binary cross-entropy on a suitable target.
- Normalize inputs and then denormalize predictions.
- Swap backend adapters to evaluate portability.
- Log epoch and loss values before introducing an early-stopping rule.

## Roadmap

The repository is still maturing. `Trainer`, `Adam`, and the base `Model` abstraction contain TODOs, while callbacks and some activation/backend methods are under development.

Priority areas:

- [ ] Complete the high-level `Trainer`
- [ ] Implement the `Adam` optimizer
- [ ] Finish callback integration
- [ ] Improve activation and backend coverage
- [ ] Add more complete training and preprocessing examples
- [ ] Expand test and documentation coverage

## Community

Issues and pull requests are welcome. Before submitting a change:

1. Add or update a focused test.
2. Run the relevant test suite.
3. Describe the learning outcome or user-facing behavior that changed.

Join the project community on Telegram: [Insane Machines](https://t.me/insane_machines)

## License

GradForge is available under the [MIT License](LICENSE.txt).
