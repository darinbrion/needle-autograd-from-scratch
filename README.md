# needle — A Minimal Automatic Differentiation Library

`needle` is a from-scratch automatic differentiation engine and neural network library built entirely in Python with a NumPy backend. It implements the core machinery that underlies frameworks like PyTorch and JAX: dynamic computational graphs, reverse-mode autodiff, and a composable module system for building and training neural networks.

This project was inspired by coursework in deep learning and machine learning systems, and built as a way to develop a ground-level understanding of how modern ML frameworks actually work under the hood.

---

## What It Does

Given any sequence of `needle` operations on `Tensor` objects, the library automatically:

1. Constructs a **directed acyclic computational graph** (DAG) tracking every operation and its inputs.
2. Traverses that graph in **reverse topological order** to propagate gradients from output back to every leaf parameter.
3. Updates parameters via **SGD** or **Adam**, using the accumulated gradients.

The result: you can define a neural network using `needle.nn` modules, call `.backward()` on a scalar loss, and every weight matrix gets its exact gradient — with no manual derivation required.

---

## Architecture

```
needle/
├── autograd.py          # Core: Op, Value, Tensor, computational graph, reverse-mode AD
├── backend_numpy.py     # NumPy CPU device abstraction
├── ops/
│   └── ops_mathematic.py  # All differentiable ops (forward + backward passes)
├── init/
│   └── init_basic.py    # Tensor initializers (rand, randn, ones, zeros, one_hot, ...)
├── optim.py             # SGD (with momentum + weight decay) and Adam optimizers
└── utils/
    ├── visualize.py         # Train/test loss and error curve plotting
    └── visualize_mnist.py   # Top-k true positive / false negative visualizer
apps/
└── simple_ml.py         # End-to-end MNIST training: softmax regression + 2-layer NN
```

---

## The Math

### Reverse-Mode Automatic Differentiation

The central challenge: given a scalar loss $\ell$ computed as a composition of operations on parameters $\theta_1, \ldots, \theta_n$, compute $\frac{\partial \ell}{\partial \theta_i}$ for each $i$ efficiently.

**Forward pass.** Each call to a `TensorOp` runs `compute()` and registers the operation in the DAG by storing `node.op` and `node.inputs`. This lazily builds the graph as computation proceeds — no separate "define then run" step needed.

**Topological sort.** Before backprop, `find_topo_sort()` performs a post-order DFS from the output node backward through `node.inputs`, producing an ordering where every node appears after all nodes it depends on. Implemented in `autograd.py`:

```python
def topo_sort_dfs(node, visited, topo_order):
    nid = id(node)
    if nid in visited:
        return
    visited.add(nid)
    for inp in node.inputs:
        topo_sort_dfs(inp, visited, topo_order)
    topo_order.append(node)
```

**Reverse pass.** `compute_gradient_of_variables()` iterates the reversed topo order. For each node $v$, it:
1. Sums all incoming partial adjoints: $\bar{v} = \sum_j \bar{v}_j$
2. Calls `node.op.gradient(v_bar, node)` — the manually derived VJP (vector-Jacobian product) for that op
3. Distributes the resulting partial adjoints to each of the node's inputs

Leaf nodes (parameters) store their accumulated adjoint in `.grad`.

### Implemented Operators (with Gradients)

Every operator implements both a `compute()` forward pass and a `gradient()` backward pass. Key derivations:

| Operator | Forward | Backward (VJP) |
|---|---|---|
| `EWiseMul` | $a \circ b$ | $\bar{a} = \bar{v} \circ b$, $\bar{b} = \bar{v} \circ a$ |
| `MatMul` | $A B$ | $\bar{A} = \bar{v} B^T$, $\bar{B} = A^T \bar{v}$ (with broadcast sum) |
| `Summation` | $\sum_{\text{axes}} a$ | Reshape + broadcast $\bar{v}$ back to input shape |
| `BroadcastTo` | broadcast $a \to$ shape | Sum $\bar{v}$ over broadcast axes, reshape |
| `Transpose` | swap axes $i, j$ | Transpose $\bar{v}$ with same axes |
| `Reshape` | reshape $a$ | Reshape $\bar{v}$ back to original shape |
| `Log` | $\ln a$ | $\bar{v} / a$ |
| `Exp` | $e^a$ | $\bar{v} \cdot e^a$ |
| `ReLU` | $\max(0, a)$ | $\bar{v} \cdot \mathbf{1}[a > 0]$ |
| `PowerScalar` | $a^s$ | $\bar{v} \cdot s \cdot a^{s-1}$ |
| `EWisePow` | $a^b$ | $\bar{a} = \bar{v} \cdot b a^{b-1}$, $\bar{b} = \bar{v} \cdot a^b \ln a$ |
| `EWiseDiv` | $a / b$ | $\bar{a} = \bar{v}/b$, $\bar{b} = -\bar{v} \cdot a / b^2$ |

### Optimizers

**SGD with momentum:**
$$u_t = \beta u_{t-1} + (1 - \beta)(g_t + \lambda \theta_t), \quad \theta_{t+1} = \theta_t - \alpha u_t$$

**Adam:**
$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad \theta_{t+1} = \theta_t - \frac{\alpha \hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Both support optional L2 weight decay applied directly to the gradient before momentum accumulation.

---

## What It Can Train

### Softmax Regression (`apps/simple_ml.py`)

Mini-batch SGD for a linear classifier on MNIST. The gradient of the softmax cross-entropy loss with respect to the weight matrix $\Theta \in \mathbb{R}^{n \times k}$:

$$\nabla_\Theta \ell = \frac{1}{m} X^T (Z - I_y)$$

where $Z$ is the row-wise softmax of the logits and $I_y$ is the one-hot label matrix. Implemented directly in NumPy before the autograd engine was complete.

Achieves **~8% test error** on MNIST with a linear model.

### Two-Layer Neural Network

Forward pass:
$$z = W_2^T \text{ReLU}(W_1^T x)$$

Gradients derived analytically and applied via mini-batch SGD:
$$G_2 = \text{softmax}(Z_1 W_2) - I_y, \quad G_1 = (Z_1 > 0) \circ (G_2 W_2^T)$$
$$\nabla_{W_1} = \frac{1}{m} X^T G_1, \quad \nabla_{W_2} = \frac{1}{m} Z_1^T G_2$$

Achieves **~1.9% test error** on MNIST with 400 hidden units.

Once the `needle` autograd engine was complete, the same network was re-implemented using `needle.Tensor` ops and `.backward()`, producing identical results — validating the correctness of the gradient implementations.

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/needle.git
cd needle
pip install -r requirements.txt

# Run MNIST training demo
python apps/simple_ml.py
```

Python 3.10+ required.

---

## Tech Stack

`Python 3.10` · `NumPy` · `Matplotlib` · `scikit-learn` (visualization only)
