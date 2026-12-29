---
description: "Tour of LewaTorch neural-network functions: activations, normalization, losses, functional operations, metrics, initializers, and utilities, with links to each detailed guide."
---

# Neural Network Functions

`LewaTorch.NN` holds ready-made math functions for building and training neural networks. This page is a tour. It shows what each table in `NN` does and where to find the full guide for each function.

You do not need to know machine learning to read this page. A few words come up again and again:

- A **tensor** is a grid of numbers. See [Tensors](./tensors.md) for the basics.
- An **activation** is a rule that changes each number in a tensor, for example by turning negative numbers into `0`.
- A **normalization** is a rule that rescales numbers so they are on a similar size.
- A **loss** is one number that says how wrong a prediction is.
- A **neural network** is a chain of layers that turns inputs into predictions. The layers learn by lowering the loss. See [Modules](./modules.md) for the layer classes.

## Stateless functions and stateful layers

The functions on this page are **stateless**. They take tensors in and return tensors out. They do not store weights, so you can call them from anywhere.

The `Modules` tables are **stateful**. A layer, such as `Modules.Linear`, stores weights that change during training. Use `NN` functions when you want a direct math call or a custom layer. Use `Modules` when you want stored weights, buffers, and training modes. Many `NN` functions have a matching module class.

## Where to find each function

The `NN` table has these parts. Open the linked guide for one function at a time.

| Table | Use it for | Guide |
| --- | --- | --- |
| `NN.Activations` | Change each number with a rule such as ReLU or sigmoid. | [Activations](./nn-activations.md) |
| `NN.Norm` | Normalize numbers so they stay on a similar scale. | [Normalization](./nn-normalization.md) |
| `NN.Losses` | Measure how wrong a prediction is. | [Losses](./nn-losses.md) |
| `NN.Functional` (convolution, pooling, padding) | Slide filters over data, summarize small regions, pad edges. | [Convolution and pooling](./nn-functional-conv-pool.md) |
| `NN.Functional` (vision helpers) | Resize images, sample grids, reorder pixels. | [Vision helpers](./nn-functional-vision.md) |
| `NN.Functional` (other operations) | Attention, dropout, random fills, sequence helpers, and shape helpers. | [Other functional operations](./nn-functional-other.md) |
| `NN.Metrics` and `NN.init` | Score predictions and fill weights with starting values. | [Metrics and initializers](./nn-metrics-init.md) |
| `NN.Image` | Resize a 4-D image tensor and pick a resize mode. | [Vision helpers](./nn-functional-vision.md) |
| `NN.Checkpoint`, `NN.Einsum`, `NN.utils`, `NN.swa_utils` | Save memory during backward, write sum formulas, prune weights, average model weights. | [Checkpointing, einsum, pruning, and SWA](./nn-module-utils.md) |
| `NN.Optimizers` | Update weights from their gradients. | [Optimizers and Schedulers](./optimizers.md) |

## Shared conventions

- Every function takes a `Tensor` unless the page says otherwise.
- Activation, normalization, and loss functions also appear in `NN.Functional` as aliases with the same arguments. Call whichever name reads better in your code.
- `FlowTensor` inputs work in `NN.Functional` where the Flow fallback supports the needed operation. See [Flow Tensors](./flow.md).
- Dimensions are 1-based. Dimension `1` is the first dimension.
- Some operations read options from a table. A `?` in a signature marks an optional argument or field.
- Training functions often take a `training` flag. When it is `true`, random behavior such as dropout is active. When it is `false`, the function behaves the same on every call.

## A short preview

:::info[Script setup]

Every example in the NN guides assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

Here is one small call from `NN.Activations`. It turns negative numbers into `0` and keeps positive numbers:

```lua
local NN = LewaTorch.NN
local x = LewaTorch.tensor({ { -1, 0 }, { 2, 3 } })

print(table.concat(NN.Activations.relu(x):to_table(), " ")) -- 0 0 2 3
```

Read [Activations](./nn-activations.md) for the full `relu` section, including its use case, tips, and gotchas.

## Next steps

- New to tensors? Read [Tensors](./tensors.md) first.
- Want layers with weights? Read [Modules](./modules.md).
- Want to train a model? Read [Optimizers and Schedulers](./optimizers.md) after [Losses](./nn-losses.md).
- Looking for one name? Use [Reference](./reference.md).
