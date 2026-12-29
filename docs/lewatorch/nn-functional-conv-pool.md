---
description: "Use the Functional linear, embedding, convolution, pooling, and padding functions one by one, with plain-language explanations and beginner examples."
---

# Functional: Linear, Convolution, Pooling, and Padding

This page documents the `LewaTorch.NN.Functional` functions that make dense (linear) connections, look up embeddings, run convolutions, pool values, and pad tensors. Each function gets its own subsection with a use case, a plain explanation, and one small example.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

If you are new to tensors, read [Tensors](./tensors.md) first. If you are new to neural networks, read the [Neural Network Functions overview](./nn.md) first.

## Shape words used on this page

A tensor shape is a list of sizes, one per dimension. This page uses these names for the dimensions:

| Name | Letter | Meaning |
| --- | --- | --- |
| Batch | `N` | How many samples are in the tensor. |
| Channel | `C` | How many separate grids or lists of numbers sit at each position. A color image has 3 channels: red, green, and blue. |
| Length | `L` | Size of a 1-D sequence. |
| Height, Width | `H`, `W` | Size of a 2-D grid. |
| Depth | `D` | Size of a third spatial direction, for 3-D grids. |

The rank (number of dimensions) tells which family works with the input:

| Input rank | Shape | Functions |
| --- | --- | --- |
| 3 | `{N, C, L}` | `conv1d`, `conv_transpose1d`, `max_pool1d`, `avg_pool1d`, `adaptive_*_pool1d`, `lp_pool1d`, `max_unpool1d` |
| 4 | `{N, C, H, W}` | `conv2d`, `conv_transpose2d`, `max_pool2d`, `avg_pool2d`, `adaptive_*_pool2d`, `lp_pool2d`, `fractional_max_pool2d`, `max_unpool2d` |
| 5 | `{N, C, D, H, W}` | `conv3d`, `conv_transpose3d`, `max_pool3d`, `avg_pool3d`, `adaptive_*_pool3d`, `lp_pool3d`, `fractional_max_pool3d`, `max_unpool3d` |

## What a convolution does

A convolution slides a small window, called a **kernel**, over the input. At each position it multiplies the numbers under the window by the kernel weights, adds them up, and writes one number to the output. The kernel is not fixed: the weights come from the `weight` tensor, so training can learn them.

Four settings control the slide:

- **stride** is how many positions the window moves each step. A stride of `2` makes the output about half as wide. Default is `1`.
- **padding** adds a border of zeros (or repeats edge values) around the input so the window can start outside the original edge. Default is `0`.
- **dilation** spreads the kernel taps apart. Dilation `2` skips every other input position. Default is `1`. Only the regular `conv*` functions accept dilation.
- **groups** splits channels into separate groups. In this library, convolution currently accepts only `groups = 1`.

A **transposed convolution** (`conv_transpose*`) runs the slide in reverse. It takes a small grid and spreads it into a larger grid. You can use it to grow the size of a feature map.

For a convolution, `input` has shape `{N, C_in, ...}` and `weight` has shape `{C_out, C_in, K...}`. Each output channel is one learned filter. The optional `bias` tensor has one number per output channel (`C_out` numbers).

For a transposed convolution, the weight order is swapped: `{C_in, C_out, K...}`. Read the weight shape tip in each subsection before you build weights.

## What pooling does

Pooling shrinks a tensor by replacing each small window with one summary number:

- **max pooling** keeps the largest number in each window.
- **average pooling** computes the mean of each window.
- **adaptive pooling** lets you name the output size directly instead of the window size.
- **Lp pooling** computes the Lp norm of each window.
- **fractional max pooling** uses randomly placed windows whose sizes are not fixed.
- **unpooling** writes pooled values back into a larger grid at recorded positions.

Pooling has no learned weights. It only reshapes and summarizes the input.

## What padding does

Padding adds extra positions around the edges of a tensor. The `padding` argument is a flat list of pairs. The first pair belongs to the last dimension, the next pair to the second-to-last dimension, and so on. Each pair is `{before, after}`.

Modes are `"constant"` (fill with one value, default `0`), `"replicate"` (copy the edge value), `"reflect"` (mirror around the edge without repeating it), and `"circular"` (wrap to the other side).

## Which function should I use?

| Task | Functions |
| --- | --- |
| Multiply features by learned weights | [linear](#linearx-weight-bias), [bilinear](#bilinearinput1-input2-weight-bias) |
| Look up rows by index | [embedding](#embeddingweight-indices), [embedding_bag](#embedding_baginput-weight-offsets) |
| 1-D convolution over a sequence | [conv1d](#conv1dinput-weight-bias), [conv_transpose1d](#conv_transpose1dinput-weight-bias) |
| 2-D convolution over a grid | [conv2d](#conv2dinput-weight-bias), [conv_transpose2d](#conv_transpose2dinput-weight-bias) |
| 3-D convolution over a volume | [conv3d](#conv3dinput-weight-bias), [conv_transpose3d](#conv_transpose3dinput-weight-bias) |
| Keep the largest value in each window | [max_pool1d](#max_pool1dinput-kernelsize-stride), [max_pool2d](#max_pool2dinput-kernelsize-stride), [max_pool3d](#max_pool3dinput-kernelsize-stride) |
| Average each window | [avg_pool1d](#avg_pool1dinput-kernelsize-stride), [avg_pool2d](#avg_pool2dinput-kernelsize-stride), [avg_pool3d](#avg_pool3dinput-kernelsize-stride) |
| Resize with a fixed output size (average) | [adaptive_avg_pool1d](#adaptive_avg_pool1dinput-outputsize), [adaptive_avg_pool2d](#adaptive_avg_pool2dinput-outputsize), [adaptive_avg_pool3d](#adaptive_avg_pool3dinput-outputsize) |
| Resize with a fixed output size (max) | [adaptive_max_pool1d](#adaptive_max_pool1dinput-outputsize), [adaptive_max_pool2d](#adaptive_max_pool2dinput-outputsize), [adaptive_max_pool3d](#adaptive_max_pool3dinput-outputsize) |
| Pool with an Lp norm | [lp_pool1d](#lp_pool1dinput-norm_type-kernel_size-stride), [lp_pool2d](#lp_pool2dinput-norm_type-kernel_size-stride), [lp_pool3d](#lp_pool3dinput-norm_type-kernel_size-stride) |
| Pool with random window sizes | [fractional_max_pool2d](#fractional_max_pool2dinput-kernel_size-output_size), [fractional_max_pool3d](#fractional_max_pool3dinput-kernel_size-output_size) |
| Put pooled values back into a larger grid | [max_unpool1d](#max_unpool1dinput-indices-kernel_size-stride), [max_unpool2d](#max_unpool2dinput-indices-kernel_size-stride), [max_unpool3d](#max_unpool3dinput-indices-kernel_size-stride) |
| Add a border around a tensor | [pad](#padinput-padding-mode-value), [constant_pad](#constant_padinput-padding-value), [reflection_pad](#reflection_padinput-padding), [replication_pad](#replication_padinput-padding), [circular_pad](#circular_padinput-padding) |

## Gradients on this page

Some functions record the steps for automatic gradient computation. Others build their result from plain numbers and do not record a graph.

| Records gradients | Does not record gradients |
| --- | --- |
| `linear`, `bilinear`, `embedding` | `embedding_bag` |
| `conv1d`, `conv2d`, `conv3d` | `adaptive_avg_pool*`, `adaptive_max_pool*` |
| `conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d` | `lp_pool1d`, `lp_pool2d`, `lp_pool3d` |
| `max_pool1d`, `max_pool2d`, `max_pool3d` | `fractional_max_pool2d`, `fractional_max_pool3d` |
| `avg_pool1d`, `avg_pool2d`, `avg_pool3d` | `max_unpool1d`, `max_unpool2d`, `max_unpool3d` |
| `pad` with mode `"constant"` (includes `constant_pad`) | `pad` with mode `"replicate"`, `"reflect"`, or `"circular"` (these raise for a grad-tracking input) |

If you need gradients through one of the functions in the right column, use the matching module layer or a differentiable operation instead. See [Modules](./modules-conv-sequence.md).

## Linear functions

### linear(x, weight, bias?)

**Use case:** Compute a weighted sum of the last dimension of `x`, the core step of a dense layer.

`linear` multiplies `x` by `weight` and adds an optional `bias`. All dimensions before the last one are treated as rows, so `x` can be 1-D, 2-D, or higher rank. In this function `weight` has shape `{in_features, out_features}` and the result has shape `{..., out_features}`. The formula is `x @ weight + bias`.

```text
Functional.linear(x: Tensor, weight: Tensor, bias: Tensor?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, 2 } })
local weight = LewaTorch.tensor({ { 1, 0 }, { 0, 1 } })
local out = F.linear(x, weight)
print(table.concat(out.shape, " ")) -- 1 2
print(table.concat(out:to_table(), " ")) -- 1 2
```

:::warning[Gotchas]

- `weight` is `{in_features, out_features}` here. A `Modules.Linear` layer stores its weight as `{out_features, in_features}` and transposes it before calling this function, so do not pass a module weight directly.
- A 1-D `bias` must have `out_features` numbers. Other bias shapes broadcast with the result when they fit.
- `x` and `weight` must have matching last sizes: `x.shape[x.ndim]` equals `weight.shape[1]`.

:::

### bilinear(input1, input2, weight, bias?)

**Use case:** Combine two input rows with one learned weight per output, for example to score a pair of vectors.

`bilinear` takes two 2-D inputs with the same batch size. Each output element is `sum_i sum_j input1[b, i] * weight[o, i, j] * input2[b, j]`, plus `bias[o]` when a bias is given. `input1` has shape `{B, I1}`, `input2` has shape `{B, I2}`, `weight` has shape `{O, I1, I2}`, and the result has shape `{B, O}`.

```text
Functional.bilinear(input1: Tensor, input2: Tensor, weight: Tensor, bias: Tensor?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x1 = LewaTorch.tensor({ { 2 } })
local x2 = LewaTorch.tensor({ { 3 } })
local weight = LewaTorch.tensor({ { { 4 } } })
local out = F.bilinear(x1, x2, weight)
print(table.concat(out.shape, " ")) -- 1 1
print(table.concat(out:to_table(), " ")) -- 24
```

:::warning[Gotchas]

- Both inputs must be 2-D. Higher-rank inputs raise `bilinear v1 expects 2D inputs`.
- `input1.shape[1]` and `input2.shape[1]` are batches and must match. `weight.shape[2]` must equal `input1.shape[2]`, and `weight.shape[3]` must equal `input2.shape[2]`.
- The optional bias must have exactly `O` numbers, where `O` is `weight.shape[1]`.
- There is no `Tensor:bilinear` method. Call `Functional.bilinear` directly.

:::

## Embedding functions

### embedding(weight, indices)

**Use case:** Look up rows of a table by number, the usual way to turn token or item IDs into vectors.

`weight` is a 2-D table with shape `{num_embeddings, embedding_dim}`. `indices` is a 1-D tensor of whole numbers. Index numbers are 1-based: `1` selects the first row. The result stacks the chosen rows and has shape `{count, embedding_dim}`.

```text
Functional.embedding(weight: Tensor, indices: Tensor) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local D = LewaTorch.Enums.DType
local weight = LewaTorch.tensor({ { 10, 20 }, { 30, 40 }, { 50, 60 } })
local indices = LewaTorch.tensor({ 3, 1 }, { 2 }, nil, D.Int64)
local out = F.embedding(weight, indices)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 50 60 10 20
```

:::warning[Gotchas]

- `indices` must be 1-D and must have an integer dtype such as `Int64`. A float index tensor raises `index_select indices must be integer dtype`.
- Index `0` is not valid. The first row is index `1`.
- Keep indices in range `1 .. num_embeddings`. A value outside that range raises an index error.

:::

:::note[Note]

- The result has a gradient path to `weight`, so you can train the table.

:::

### embedding_bag(input, weight, offsets?)

**Use case:** Turn several IDs into one vector by adding, averaging, or taking the max of their rows. Use it for bags of words or variable-length ID lists.

`embedding_bag` looks up rows of `weight` (shape `{num_embeddings, embedding_dim}`) and reduces each bag to one row. The output has shape `{num_bags, embedding_dim}`.

For a flat 1-D `input`, each entry of `offsets` marks where a bag starts. Offsets count entries from `0`, not `1`. When `offsets` is omitted, all entries form one bag. A 2-D `input` treats each row as its own bag; `offsets` is ignored in that case.

```text
Functional.embedding_bag(
    input: Tensor,
    weight: Tensor,
    offsets: Tensor?,
    max_norm: number?,
    norm_type: number?,
    scale_grad_by_freq: boolean?,
    mode: string?,
    sparse: boolean?,
    per_sample_weights: Tensor?,
    include_last_offset: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local D = LewaTorch.Enums.DType
local weight = LewaTorch.tensor({ { 1, 0 }, { 0, 1 }, { 2, 2 } })
local ids = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, nil, D.Int64)
local offsets = LewaTorch.tensor({ 0, 2 }, { 2 }, nil, D.Int64)
local out = F.embedding_bag(ids, weight, offsets)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 1 2 2
```

:::warning[Gotchas]

- `mode` is `"sum"` (default), `"mean"`, or `"max"`. Any other string raises `embedding_bag: mode must be sum, mean or max`.
- Offsets are **0-based** start positions into the flat input. The first bag starts at `0`. Values must not decrease, and each value must be in range `0 .. #input`.
- With `include_last_offset = true`, the final offset is the end of the last bag. The number of bags is then `#offsets - 1`, not `#offsets`.
- `per_sample_weights` must have the same number of entries as the input. Each looked-up row is multiplied by its weight before the bag is reduced.
- `max_norm` rescales any row whose norm is larger than the limit. `norm_type` defaults to `2`. A zero row with `max_norm` set raises `embedding_bag: max_norm on a zero embedding is undefined`.
- `scale_grad_by_freq` and `sparse` are accepted but have no effect in this implementation.
- This function does not record autograd history. Gradients do not flow back through it.

:::

:::note[Note]

- The output has a floating dtype: the weight's dtype when it is floating point, otherwise `Float32`.

:::

## 1-D convolution functions

### conv1d(input, weight, bias?)

**Use case:** Slide a learned filter over a 1-D sequence, such as a waveform or a row of token features.

`input` has shape `{N, C_in, L}` and `weight` has shape `{C_out, C_in, K}`, where `K` is the kernel length. The optional `bias` has `C_out` numbers. The output has shape `{N, C_out, L_out}` with `L_out = floor((L + 2 * padding - dilation * (K - 1) - 1) / stride + 1)`.

```text
Functional.conv1d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor?,
    stride: number?,
    padding: number?,
    dilation: number?,
    groups: number?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 } } })
local weight = LewaTorch.tensor({ { { 2, 3 } } })
local out = F.conv1d(x, weight)
print(table.concat(out.shape, " ")) -- 1 1 3
print(table.concat(out:to_table(), " ")) -- 8 13 18
```

:::warning[Gotchas]

- Input must be 3-D. A wrong rank raises `conv1d input must be 3D [N,C_in,L]`.
- Stride, padding, dilation, and groups are single numbers here, not tables.
- Only `groups = 1` is supported. A larger group count raises `conv2d only supports groups=1 for now`.

:::

:::note[Note]

- The result has a gradient path through the convolution.

:::

### conv_transpose1d(input, weight, bias?)

**Use case:** Grow a 1-D sequence by spreading each input value across a wider output, often to undo a convolution in a decoder.

`input` has shape `{N, C_in, L}` and `weight` has shape `{C_in, C_out, K}`. Note that the channel order is swapped compared with `conv1d`. The output length is `(L - 1) * stride - 2 * padding + dilation * (K - 1) + outputPadding + 1`.

```text
Functional.conv_transpose1d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor?,
    stride: number?,
    padding: number?,
    outputPadding: number?,
    groups: number?,
    dilation: number?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { 1, 2 } } })
local weight = LewaTorch.tensor({ { { 1, 1 } } })
local out = F.conv_transpose1d(x, weight, nil, 2)
print(table.concat(out.shape, " ")) -- 1 1 4
print(table.concat(out:to_table(), " ")) -- 1 1 2 2
```

:::warning[Gotchas]

- The argument order puts `outputPadding` before `groups` and `dilation`. To set `dilation`, pass `nil` for the earlier optional arguments: `(x, w, nil, nil, nil, nil, 1, 2)`.
- `weight` is `{C_in, C_out, K}`, not `{C_out, C_in, K}`.
- `outputPadding`, `padding`, `stride`, and `dilation` must be non-negative integers. Only `groups = 1` is supported.

:::

:::note[Note]

- `stride` defaults to `1`, `padding` to `0`, `outputPadding` to `0`, and `dilation` to `1`. `outputPadding` only extends the output; positions it adds stay zero.

:::

## 2-D convolution functions

### conv2d(input, weight, bias?)

**Use case:** Detect local patterns in a grid, such as edges in an image or feature maps in a vision model.

`input` has shape `{N, C_in, H, W}` and `weight` has shape `{C_out, C_in, KH, KW}`. `stride`, `padding`, and `dilation` accept one number (used for both directions) or a table `{height, width}`. The output shape is `{N, C_out, H_out, W_out}` with `H_out = floor((H + 2 * padding[1] - dilation[1] * (KH - 1) - 1) / stride[1] + 1)` and the same formula for width.

```text
Functional.conv2d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor?,
    stride: number | {number}?,
    padding: number | {number}?,
    dilation: number | {number}?,
    groups: number?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local weight = LewaTorch.tensor({ { { { 1 } } } })
local out = F.conv2d(x, weight)
print(table.concat(out.shape, " ")) -- 1 1 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotchas]

- Input must be 4-D and weight must be 4-D. The channel count of the input must equal `weight.shape[2]` (`conv2d C_in mismatch`).
- Only `groups = 1` is supported right now. Any other value raises `conv2d only supports groups=1 for now`.
- Each channel count, stride, padding, and dilation entry must be a whole number: stride and dilation must be at least `1`, and padding must be `0` or more.
- The output height and width must be at least `1`. A kernel larger than the padded input raises `conv2d output spatial size must be >= 1`.
- Bias must have exactly `C_out` numbers (`conv2d bias must match C_out`).

:::

### conv_transpose2d(input, weight, bias?)

**Use case:** Grow a 2-D grid, for example to upsample feature maps in an image generator.

`input` has shape `{N, C_in, H, W}` and `weight` has shape `{C_in, C_out, KH, KW}`. The channel order is swapped compared with `conv2d`. Each output side is `(in - 1) * stride - 2 * padding + dilation * (K - 1) + outputPadding + 1`.

```text
Functional.conv_transpose2d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor?,
    stride: number | {number}?,
    padding: number | {number}?,
    outputPadding: number | {number}?,
    groups: number?,
    dilation: number | {number}?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local weight = LewaTorch.tensor({ { { { 1 } } } })
local out = F.conv_transpose2d(x, weight, nil, 2)
print(table.concat(out.shape, " ")) -- 1 1 3 3
print(table.concat(out:to_table(), " ")) -- 1 0 2 0 0 0 3 0 4
```

:::tip[Tip]

- The argument order is `stride`, `padding`, `outputPadding`, `groups`, `dilation`. Use `nil` to skip an optional argument.

:::

:::warning[Gotchas]

- `weight` is `{C_in, C_out, KH, KW}`. Passing a `conv2d` weight gives a channel mismatch.
- Only `groups = 1` is supported. A different value raises `conv_transpose only supports groups=1 for now`.
- `padding` and `outputPadding` must be non-negative integers. Stride and dilation must be at least `1`.

:::

:::note[Note]

- `outputPadding` only makes the output larger. The positions it adds stay zero.

:::

## 3-D convolution functions

### conv3d(input, weight, bias?)

**Use case:** Detect patterns in a volume, such as a stack of frames over time or a 3-D medical scan.

`input` has shape `{N, C_in, D, H, W}` and `weight` has shape `{C_out, C_in, KD, KH, KW}`. `stride`, `padding`, and `dilation` accept one number or a table of three numbers. Each output side follows the same formula as `conv2d`, one per spatial dimension.

```text
Functional.conv3d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor?,
    stride: number | {number}?,
    padding: number | {number}?,
    dilation: number | {number}?,
    groups: number?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({
    { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } },
})
local weight = LewaTorch.tensor({ { { { { 2 } } } } })
local out = F.conv3d(x, weight)
print(table.concat(out.shape, " ")) -- 1 1 2 2 2
print(table.concat(out:to_table(), " ")) -- 2 4 6 8 10 12 14 16
```

:::warning[Gotchas]

- Input must be 5-D and weight must be 5-D. A wrong rank raises `conv3d input must be 5D [N,C_in,D,H,W]` or `conv3d weight must be 5D [C_out,C_in/groups,KD,KH,KW]`.
- Only `groups = 1` is supported (`conv3d only supports groups=1 for now`).
- Bias must have exactly `C_out` numbers (`conv3d bias must match C_out`).
- Every output side must be at least `1` (`conv3d output spatial size must be >= 1`).

:::

### conv_transpose3d(input, weight, bias?)

**Use case:** Grow a 3-D volume, for example in a 3-D decoder or video generator.

`input` has shape `{N, C_in, D, H, W}` and `weight` has shape `{C_in, C_out, KD, KH, KW}`. The output side formula matches `conv_transpose2d` in each of the three directions.

```text
Functional.conv_transpose3d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor?,
    stride: number | {number}?,
    padding: number | {number}?,
    outputPadding: number | {number}?,
    groups: number?,
    dilation: number | {number}?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { { 1 } } } } })
local weight = LewaTorch.tensor({
    { { { { 1, 1 }, { 1, 1 } }, { { 1, 1 }, { 1, 1 } } } },
})
local out = F.conv_transpose3d(x, weight)
print(table.concat(out.shape, " ")) -- 1 1 2 2 2
print(table.concat(out:to_table(), " ")) -- 1 1 1 1 1 1 1 1
```

:::warning[Gotchas]

- `weight` is `{C_in, C_out, KD, KH, KW}`, with the channels swapped relative to `conv3d`.
- Only `groups = 1` is supported, and every stride, padding, outputPadding, and dilation value must be a whole number in its valid range.

:::

:::note[Note]

- The optional arguments follow the same order as in `conv_transpose2d`.

:::

## Pooling functions

### max_pool1d(input, kernelSize, stride?)

**Use case:** Keep the largest value in each window along a 1-D sequence, for example to find the strongest response in a region.

`input` has shape `{N, C, L}`. The window has length `kernelSize`. `stride` defaults to `kernelSize`, so windows do not overlap unless you ask. `padding` defaults to `0`. The output length is `floor((L + 2 * padding - kernelSize) / stride + 1)`.

```text
Functional.max_pool1d(
    input: Tensor,
    kernelSize: number,
    stride: number?,
    padding: number?,
    dilation: number?,
    ceilMode: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { 1, 5, 2, 4 } } })
local out = F.max_pool1d(x, 2)
print(table.concat(out.shape, " ")) -- 1 1 2
print(table.concat(out:to_table(), " ")) -- 5 4
```

:::warning[Gotchas]

- `kernelSize`, `stride`, and `padding` must be whole numbers. Kernel and stride must be at least `1`.
- `dilation` and `ceilMode = true` are not supported. Passing any dilation value raises `max_pool1d dilation not supported`; `ceilMode = true` raises `max_pool1d ceilMode not supported`.
- Input must be 3-D. A wrong rank raises `max_pool1d input must be 3D [N,C,L]`.

:::

:::note[Note]

- The output keeps the same channels as the input. Only the last dimension shrinks.

:::

### max_pool2d(input, kernelSize, stride?)

**Use case:** Keep the strongest response in each 2-D window, the common way to shrink image feature maps.

`input` has shape `{N, C, H, W}`. `kernelSize`, `stride`, and `padding` accept one number or a table `{height, width}`. `stride` defaults to `kernelSize` and `padding` to `0`. Output height is `floor((H + 2 * padding[1] - kernelSize[1]) / stride[1] + 1)` and width uses the same formula.

```text
Functional.max_pool2d(
    input: Tensor,
    kernelSize: number | {number},
    stride: number | {number}?,
    padding: number | {number}?,
    dilation: number | {number}?,
    ceilMode: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = F.max_pool2d(x, 2)
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 4
```

:::warning[Gotchas]

- Input must be 4-D (`max_pool2d input must be 4D [N,C,H,W]`).
- `dilation` is not implemented: any non-`nil` value raises `max_pool2d dilation not supported`. `ceilMode = true` raises `max_pool2d ceilMode not supported`.
- The output size must stay at least `1` in both directions (`max_pool2d output spatial size must be >= 1`).

:::

:::note[Note]

- Pooling keeps the input dtype and does not change the channel count.

:::

### max_pool3d(input, kernelSize, stride?)

**Use case:** Keep the largest value in each 3-D window, for example to shrink a volume of features.

`input` has shape `{N, C, D, H, W}`. `kernelSize`, `stride`, and `padding` accept one number or a table of three numbers. `stride` defaults to `kernelSize`; `padding` defaults to `0`. Each output side follows the same floor formula as `max_pool2d`.

```text
Functional.max_pool3d(
    input: Tensor,
    kernelSize: number | {number},
    stride: number | {number}?,
    padding: number | {number}?,
    dilation: number | {number}?,
    ceilMode: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({
    { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } },
})
local out = F.max_pool3d(x, 2)
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 8
```

:::warning[Gotchas]

- Input must be 5-D (`max_pool3d input must be 5D [N,C,D,H,W]`).
- `dilation` and `ceilMode = true` are not supported (`max_pool3d dilation not supported`, `max_pool3d ceilMode not supported`).
- Kernel, stride, and padding values must be whole numbers. Kernel and stride must be positive.
- The computed output size in each direction must be at least `1`.

:::

### avg_pool1d(input, kernelSize, stride?)

**Use case:** Replace each 1-D window with its average, for example to smooth a feature sequence.

`input` has shape `{N, C, L}`. The window has length `kernelSize`. `stride` defaults to `kernelSize` and `padding` defaults to `0`. The output length is `floor((L + 2 * padding - kernelSize) / stride + 1)`.

```text
Functional.avg_pool1d(
    input: Tensor,
    kernelSize: number,
    stride: number?,
    padding: number?,
    ceilMode: boolean?,
    countIncludePad: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 } } })
local out = F.avg_pool1d(x, 2)
print(table.concat(out.shape, " ")) -- 1 1 2
print(table.concat(out:to_table(), " ")) -- 1.5 3.5
```

:::warning[Gotchas]

- `countIncludePad` defaults to `true`, so a window that touches padded zeros divides by the full kernel size. Pass `false` to divide only by the number of real input values in the window.
- `ceilMode = true` raises `avg_pool1d ceilMode not supported`. Only `false` or `nil` work.
- Input must be 3-D. Kernel and stride must be positive whole numbers; padding must be `0` or more.

:::

### avg_pool2d(input, kernelSize, stride?)

**Use case:** Average each 2-D window to shrink an image feature map or blur it.

`input` has shape `{N, C, H, W}`. `kernelSize`, `stride`, and `padding` accept one number or two numbers as a table. `stride` defaults to `kernelSize` and `padding` to `0`.

```text
Functional.avg_pool2d(
    input: Tensor,
    kernelSize: number | {number},
    stride: number | {number}?,
    padding: number | {number}?,
    ceilMode: boolean?,
    countIncludePad: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = F.avg_pool2d(x, 2)
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 2.5
```

:::warning[Gotchas]

- `countIncludePad` defaults to `true`. With padding, a window that reaches into the padded border includes those zeros in the divisor. Pass `false` to average only the in-bounds values.
- `ceilMode = true` raises `avg_pool2d ceilMode not supported`.
- Input must be 4-D. Kernel and stride must be positive whole numbers; padding must be `0` or more.

:::

### avg_pool3d(input, kernelSize, stride?)

**Use case:** Average each 3-D window to shrink a volume of features.

`input` has shape `{N, C, D, H, W}`. `kernelSize`, `stride`, and `padding` accept one number or a table of three numbers. Defaults are the same as for `avg_pool2d`.

```text
Functional.avg_pool3d(
    input: Tensor,
    kernelSize: number | {number},
    stride: number | {number}?,
    padding: number | {number}?,
    ceilMode: boolean?,
    countIncludePad: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({
    { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } },
})
local out = F.avg_pool3d(x, 2)
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 4.5
```

:::warning[Gotchas]

- Input must be 5-D (`avg_pool3d input must be 5D [N,C,D,H,W]`).
- `ceilMode = true` raises `avg_pool3d ceilMode not supported`.
- Each output side must be at least `1`.

:::

:::note[Note]

- `countIncludePad` works the same way as in `avg_pool2d`.

:::

### adaptive_avg_pool1d(input, outputSize)

**Use case:** Shrink a 1-D sequence to an exact length, no matter what the input length is.

`input` has shape `{N, C, L}` and `outputSize` is the wanted length. The input is divided into `outputSize` regions, and each region becomes the mean of its values. The output has shape `{N, C, outputSize}`.

```text
Functional.adaptive_avg_pool1d(input: Tensor, outputSize: number) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { 1, 2, 3, 4, 5, 6 } } })
local out = F.adaptive_avg_pool1d(x, 2)
print(table.concat(out.shape, " ")) -- 1 1 2
print(table.concat(out:to_table(), " ")) -- 2 5
```

:::warning[Gotchas]

- `outputSize` must be a positive whole number (`adaptive pool output_size must be a positive integer`).
- Input must be 3-D (`adaptive_avg_pool1d input must be 3D [N,C,L]`).
- This function does not record autograd history. It is best for inference or preprocessing.

:::

:::note[Note]

- The region edges use `floor(start * L / outputSize)` and `ceil(end * L / outputSize)`. This is the standard adaptive pooling rule.

:::

### adaptive_avg_pool2d(input, outputSize)

**Use case:** Resize a 2-D feature map to a fixed height and width before a linear layer.

`input` has shape `{N, C, H, W}`. `outputSize` is a table `{outH, outW}`. Each output cell is the mean of its region. The output has shape `{N, C, outH, outW}`.

```text
Functional.adaptive_avg_pool2d(input: Tensor, outputSize: {number}) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = F.adaptive_avg_pool2d(x, { 1, 1 })
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 2.5
```

:::warning[Gotchas]

- `outputSize` must be a table of two positive whole numbers. A plain number raises an output-size error for 2-D input.
- Input must be 4-D (`adaptive_avg_pool2d input must be 4D [N,C,H,W]`).
- This function does not record autograd history.

:::

### adaptive_avg_pool3d(input, outputSize)

**Use case:** Resize a 3-D feature volume to a fixed depth, height, and width.

`input` has shape `{N, C, D, H, W}`. `outputSize` is a table `{outD, outH, outW}`. Each output cell is the mean of its region. The output has shape `{N, C, outD, outH, outW}`.

```text
Functional.adaptive_avg_pool3d(input: Tensor, outputSize: {number}) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({
    { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } },
})
local out = F.adaptive_avg_pool3d(x, { 1, 1, 1 })
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 4.5
```

:::warning[Gotchas]

- `outputSize` must be a table of three positive whole numbers.
- Input must be 5-D (`adaptive_avg_pool3d input must be 5D [N,C,D,H,W]`).
- This function does not record autograd history.

:::

### adaptive_max_pool1d(input, outputSize)

**Use case:** Shrink a 1-D sequence to an exact length while keeping the largest value in each region.

`input` has shape `{N, C, L}` and `outputSize` is the wanted length. Each region becomes its maximum value. The output has shape `{N, C, outputSize}`.

```text
Functional.adaptive_max_pool1d(input: Tensor, outputSize: number) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { 5, 1, 7, 2, 8, 3 } } })
local out = F.adaptive_max_pool1d(x, 2)
print(table.concat(out.shape, " ")) -- 1 1 2
print(table.concat(out:to_table(), " ")) -- 7 8
```

:::warning[Gotchas]

- `outputSize` must be a positive whole number.
- Input must be 3-D (`adaptive_max_pool1d input must be 3D [N,C,L]`).
- Unlike `max_pool1d`, this function returns only the values. It does not return indices.
- This function does not record autograd history.

:::

### adaptive_max_pool2d(input, outputSize)

**Use case:** Resize a 2-D feature map to a fixed size while keeping the strongest value in each region.

`input` has shape `{N, C, H, W}`. `outputSize` is a table `{outH, outW}`. Each output cell is the maximum of its region. The output has shape `{N, C, outH, outW}`.

```text
Functional.adaptive_max_pool2d(input: Tensor, outputSize: {number}) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = F.adaptive_max_pool2d(x, { 1, 1 })
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 4
```

:::warning[Gotchas]

- `outputSize` must be a table of two positive whole numbers.
- Input must be 4-D (`adaptive_max_pool2d input must be 4D [N,C,H,W]`).
- This function returns only values, not indices, and does not record autograd history.

:::

### adaptive_max_pool3d(input, outputSize)

**Use case:** Resize a 3-D volume to a fixed size while keeping the strongest value in each region.

`input` has shape `{N, C, D, H, W}`. `outputSize` is a table `{outD, outH, outW}`. Each output cell is the maximum of its region.

```text
Functional.adaptive_max_pool3d(input: Tensor, outputSize: {number}) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({
    { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } },
})
local out = F.adaptive_max_pool3d(x, { 1, 1, 1 })
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 8
```

:::warning[Gotchas]

- `outputSize` must be a table of three positive whole numbers.
- Input must be 5-D (`adaptive_max_pool3d input must be 5D [N,C,D,H,W]`).
- This function returns only values, not indices, and does not record autograd history.

:::

### lp_pool1d(input, norm_type, kernel_size, stride?)

**Use case:** Pool a 1-D sequence with an Lp norm instead of a plain average or max. The norm gives more weight to larger values when `norm_type` is larger.

For each window, `lp_pool1d` computes `(|v1|^p + |v2|^p + ...)^(1/p)`, where `p` is `norm_type`. The window has length `kernel_size` and moves by `stride`. The output length is `floor((L - kernel_size) / stride + 1)`, or `ceil((L - kernel_size) / stride) + 1` with `ceil_mode = true`.

```text
Functional.lp_pool1d(
    input: Tensor,
    norm_type: number,
    kernel_size: number | {number},
    stride: number | {number}?,
    ceil_mode: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { 3, 4, 0, 0 } } })
local out = F.lp_pool1d(x, 2, 2)
print(table.concat(out.shape, " ")) -- 1 1 2
print(table.concat(out:to_table(), " ")) -- 5 0
```

:::warning[Gotchas]

- `norm_type` must be a positive number. `math.huge` gives the maximum absolute value in the window.
- Input must be 3-D (`lp_pool1d: expected a 3-D input` style error). Kernel and stride values must be positive whole numbers.
- This function does not record autograd history.

:::

:::note[Note]

- `stride` defaults to `kernel_size`. `ceil_mode` defaults to `false`.

:::

### lp_pool2d(input, norm_type, kernel_size, stride?)

**Use case:** Pool a 2-D grid with an Lp norm, for example `norm_type = 2` for root-sum-square energy.

`input` has shape `{N, C, H, W}`. `norm_type` is `p`, and `kernel_size` and `stride` accept one number or a table `{height, width}`. Each window value is `(sum |v|^p)^(1/p)` over the window. `stride` defaults to `kernel_size`. `ceil_mode` changes the size formula to `ceil((in - k) / s) + 1`.

```text
Functional.lp_pool2d(
    input: Tensor,
    norm_type: number,
    kernel_size: number | {number},
    stride: number | {number}?,
    ceil_mode: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 3, 0 }, { 4, 0 } } } })
local out = F.lp_pool2d(x, 2, { 2, 2 })
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 5
```

:::warning[Gotchas]

- Input must be 4-D. `kernel_size` and `stride` must have two positive whole entries when given as tables.
- This function does not record autograd history.

:::

:::note[Notes]

- `ceil_mode = true` allows a last window that extends past the input edge. Only in-bounds values count in the norm.
- `norm_type = math.huge` returns the maximum absolute value in each window.

:::

### lp_pool3d(input, norm_type, kernel_size, stride?)

**Use case:** Pool a 3-D volume with an Lp norm.

`input` has shape `{N, C, D, H, W}`. `norm_type` is `p`, and `kernel_size` and `stride` accept one number or a table of three numbers. Each output value is `(sum |v|^p)^(1/p)` over its window.

```text
Functional.lp_pool3d(
    input: Tensor,
    norm_type: number,
    kernel_size: number | {number},
    stride: number | {number}?,
    ceil_mode: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({
    { { { { 3, 4 }, { 0, 0 } }, { { 0, 0 }, { 0, 0 } } } },
})
local out = F.lp_pool3d(x, 2, { 2, 2, 2 })
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 5
```

:::warning[Gotchas]

- Input must be 5-D. Kernel and stride values must be positive whole numbers.
- This function does not record autograd history.

:::

:::note[Note]

- `ceil_mode` defaults to `false`.

:::

### fractional_max_pool2d(input, kernel_size, output_size?)

**Use case:** Shrink a 2-D grid with max pooling while letting the window placement vary at random from step to step.

`fractional_max_pool2d` splits the input into `output_size` regions of random width and takes the maximum of each region's window. Give `output_size` or `output_ratio`, not neither. `output_ratio` is a fraction of the input side; the region count is `max(1, floor(side * ratio))`. `kernel_size` accepts one number or `{kh, kw}`.

```text
Functional.fractional_max_pool2d(
    input: Tensor,
    kernel_size: number | {number},
    output_size: number | {number}?,
    output_ratio: number | {number}?,
    return_indices: boolean?
) -> (Tensor, Tensor?)
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = F.fractional_max_pool2d(x, 2, { 1, 1 })
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 4
```

:::tip[Tip]

- Window starts use `math.random`. Call `LewaTorch.seed(n)` before the call when you need the same output twice.

:::

:::warning[Gotchas]

- You must pass `output_size` or `output_ratio`. Passing neither raises `fractional_max_pool2d: either output_size or output_ratio must be given`.
- Each `kernel_size` entry must be a positive whole number and must not exceed the matching input side (`kernel_size cannot exceed input size`).
- Input must be 4-D (`fractional_max_pool2d: expected a 4-D input`). This function does not record autograd history.

:::

:::note[Note]

- With `return_indices = true`, the second result is an `Int64` tensor of 1-based positions in the input plane. Otherwise only the values are returned.

:::

### fractional_max_pool3d(input, kernel_size, output_size?)

**Use case:** Shrink a 3-D volume with fractional max pooling, where window placement varies at random.

`input` has shape `{N, C, D, H, W}`. `kernel_size`, `output_size`, and `output_ratio` accept one number or a table of three numbers. The rules match `fractional_max_pool2d`.

```text
Functional.fractional_max_pool3d(
    input: Tensor,
    kernel_size: number | {number},
    output_size: number | {number}?,
    output_ratio: number | {number}?,
    return_indices: boolean?
) -> (Tensor, Tensor?)
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({
    { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } },
})
local out = F.fractional_max_pool3d(x, 2, { 1, 1, 1 })
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 8
```

:::tip[Tip]

- Window starts use `math.random`. Seed with `LewaTorch.seed(n)` when you need repeatable results.

:::

:::warning[Gotchas]

- You must pass `output_size` or `output_ratio`.
- Input must be 5-D. Kernel entries cannot exceed the matching input side.
- This function does not record autograd history.

:::

:::note[Note]

- `return_indices = true` adds a second `Int64` result with 1-based input-plane positions.

:::

### max_unpool1d(input, indices, kernel_size, stride?)

**Use case:** Write pooled 1-D values back into a larger grid at the positions they came from.

`input` contains pooled values and `indices` has the same shape. Each index is a 1-based position inside the output plane for that batch and channel. Values are written to those positions; all other output positions stay `0`. Give an explicit `output_size`, or give `kernel_size` (plus optional `stride` and `padding`) so the size is computed as `(in - 1) * stride - 2 * padding + kernel_size`.

```text
Functional.max_unpool1d(
    input: Tensor,
    indices: Tensor,
    kernel_size: number | {number},
    stride: number | {number}?,
    padding: number | {number}?,
    output_size: number | {number}?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local D = LewaTorch.Enums.DType
local x = LewaTorch.tensor({ { { 5, 4 } } })
local indices = LewaTorch.tensor({ { { 1, 4 } } }, { 1, 1, 2 }, nil, D.Int64)
local out = F.max_unpool1d(x, indices, 2, 2)
print(table.concat(out.shape, " ")) -- 1 1 4
print(table.concat(out:to_table(), " ")) -- 5 0 0 4
```

:::warning[Gotchas]

- Input and indices must both be 3-D (`max_unpool1d: input and indices must be 3-D`). `indices` needs integer values that are whole numbers from `1` to the output plane size (out-of-range raises `max_unpool1d: index out of range`).
- If you pass `output_size`, it wins over the size computed from `kernel_size`. If you pass neither, the call raises `max_unpool1d: either output_size or kernel_size must be given`.
- Indices are positions in the **output**, not kernel offsets. The matching `max_pool1d` does not return indices, so build them yourself or match the layout of your pooling code.
- This function does not record autograd history. Duplicate indices keep the last written value.

:::

### max_unpool2d(input, indices, kernel_size, stride?)

**Use case:** Write pooled 2-D values back into a larger grid, the reverse of a max pooling step.

`input` and `indices` have shape `{N, C, h, w}`. `indices` holds 1-based positions inside each output plane (row-major order). `kernel_size`, `stride`, `padding`, and `output_size` accept one number or a table of two numbers. The output has shape `{N, C, outH, outW}`; positions without an index stay `0`.

```text
Functional.max_unpool2d(
    input: Tensor,
    indices: Tensor,
    kernel_size: number | {number},
    stride: number | {number}?,
    padding: number | {number}?,
    output_size: number | {number}?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local D = LewaTorch.Enums.DType
local x = LewaTorch.tensor({ { { { 7 } } } })
local indices = LewaTorch.tensor({ { { { 1 } } } }, { 1, 1, 1, 1 }, nil, D.Int64)
local out = F.max_unpool2d(x, indices, { 2, 2 })
print(table.concat(out.shape, " ")) -- 1 1 2 2
print(table.concat(out:to_table(), " ")) -- 7 0 0 0
```

:::warning[Gotchas]

- Input and indices must both be 4-D (`max_unpool2d: input and indices must be 4-D`).
- Each index must be an integer from `1` to `outH * outW`. A zero index or an index past the end raises an index-out-of-range error.
- This function does not record autograd history.

:::

:::note[Note]

- Without `output_size`, the side is computed as `(in - 1) * stride - 2 * padding + kernel_size`. `stride` defaults to `kernel_size` and `padding` to `0`.

:::

### max_unpool3d(input, indices, kernel_size, stride?)

**Use case:** Write pooled 3-D values back into a larger volume, the reverse of a 3-D max pooling step.

`input` and `indices` have shape `{N, C, d, h, w}`. `indices` holds 1-based positions inside each output plane in row-major order. The output has shape `{N, C, outD, outH, outW}`; written positions get their pooled value, and the rest stay `0`.

```text
Functional.max_unpool3d(
    input: Tensor,
    indices: Tensor,
    kernel_size: number | {number},
    stride: number | {number}?,
    padding: number | {number}?,
    output_size: number | {number}?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local D = LewaTorch.Enums.DType
local x = LewaTorch.tensor({ { { { { 7 } } } } })
local indices = LewaTorch.tensor({ { { { { 1 } } } } }, { 1, 1, 1, 1, 1 }, nil, D.Int64)
local out = F.max_unpool3d(x, indices, { 2, 2, 2 })
print(table.concat(out.shape, " ")) -- 1 1 2 2 2
print(table.concat(out:to_table(), " ")) -- 7 0 0 0 0 0 0 0
```

:::tip[Tip]

- Give `output_size`, or give `kernel_size` (plus optional `stride` and `padding`) so the size is computed for you.

:::

:::warning[Gotchas]

- Input and indices must both be 5-D (`max_unpool3d: input and indices must be 5-D`).
- Each index must be in range `1 .. outD * outH * outW`. An out-of-range index raises an error.
- This function does not record autograd history.

:::

## Padding functions

### pad(input, padding, mode?, value?)

**Use case:** Add a border around a tensor, or crop it, before a convolution or another grid operation.

`padding` is a flat list of pairs `{before, after}`. The first pair is for the last dimension, the next pair is for the second-to-last dimension, and so on. The list length must be even and at most twice the number of dimensions.

`mode` defaults to `"constant"` and fills new positions with `value` (default `0`). `"replicate"` copies the nearest edge value, `"reflect"` mirrors around the edge, and `"circular"` wraps around to the other side.

```text
Functional.pad(
    input: Tensor,
    padding: {number},
    mode: string?,
    value: number?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = F.pad(x, { 1, 0 })
print(table.concat(out.shape, " ")) -- 2 3
print(table.concat(out:to_table(), " ")) -- 0 1 2 0 3 4
```

:::warning[Gotchas]

- The order of `padding` is last dimension first: `{ left, right }` for width, then `{ top, bottom }` for height, and so on. It is easy to put the height pair first by mistake.
- A wrong list length raises `pad: padding length must be even` or `pad: padding covers more dims than input`.
- The mode must be `"constant"`, `"replicate"`, `"reflect"`, or `"circular"`. Any other string raises `pad: unknown mode`.
- Only `"constant"` records gradients. With `mode = "constant"` and `input.requires_grad = true`, negative padding values crop the tensor; cropping an entire dimension raises `pad: negative padding crops entire dimension`.
- `"replicate"`, `"reflect"`, and `"circular"` raise on a grad-tracking input. Detach the input first, or use `"constant"`.

:::

:::note[Note]

- `value` is used only in `"constant"` mode.

:::

### constant_pad(input, padding, value)

**Use case:** Add a border filled with one constant number, usually `0`.

`constant_pad` is a short form of `pad(input, padding, "constant", value)`. The `padding` order is the same as in `pad`: last dimension first.

```text
Functional.constant_pad(input: Tensor, padding: {number}, value: number) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { 1, 2 }, { 3, 4 } })
local out = F.constant_pad(x, { 1, 1 }, 9)
print(table.concat(out.shape, " ")) -- 2 4
print(table.concat(out:to_table(), " ")) -- 9 1 2 9 9 3 4 9
```

:::warning[Gotcha]

- The signature requires `value` (no `?`). Pass `0` when you want zero padding.

:::

:::note[Notes]

- `padding` follows the same last-dimension-first order as `pad`.
- This form uses `"constant"` mode, so it records gradients and also accepts negative padding values on a grad-tracking input.

:::

### reflection_pad(input, padding)

**Use case:** Pad an image or signal by mirroring it around the edge, without repeating the edge value.

`reflection_pad` is a short form of `pad(input, padding, "reflect")`. For an input `{ 1, 2, 3 }` padded by two on the left, the border reads `3, 2` before `1`. The edge value itself is not repeated.

```text
Functional.reflection_pad(input: Tensor, padding: {number}) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ 1, 2, 3 })
local out = F.reflection_pad(x, { 2, 1 })
print(table.concat(out.shape, " ")) -- 6
print(table.concat(out:to_table(), " ")) -- 3 2 1 2 3 2
```

:::warning[Gotchas]

- This form raises on a grad-tracking input because it has no backward rule. Detach the input first, or use `constant_pad`.
- The list length must be even and cover at most twice the tensor rank.

:::

:::note[Notes]

- The mirror does not include the edge value twice: on the left of `{1, 2, 3}` you get `3, 2`, not `3, 3`.
- When padding is wider than the dimension, the mirror bounces back and forth again.

:::

### replication_pad(input, padding)

**Use case:** Pad an image or signal by repeating its edge values.

`replication_pad` is a short form of `pad(input, padding, "replicate")`. New positions take the value of the nearest original edge along that dimension.

```text
Functional.replication_pad(input: Tensor, padding: {number}) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ 1, 2, 3 })
local out = F.replication_pad(x, { 2, 1 })
print(table.concat(out.shape, " ")) -- 6
print(table.concat(out:to_table(), " ")) -- 1 1 1 2 3 3
```

:::warning[Gotcha]

- This form raises on a grad-tracking input because it has no backward rule.

:::

:::note[Notes]

- Padding by two on the left repeats the first value twice. It does not mirror.
- `padding` uses the same last-dimension-first pair order as `pad`.

:::

### circular_pad(input, padding)

**Use case:** Pad an image or signal by wrapping values from the other side, as if the tensor were periodic.

`circular_pad` is a short form of `pad(input, padding, "circular")`. A new position on the left takes values from the end of the tensor, and a new position on the right takes values from the start.

```text
Functional.circular_pad(input: Tensor, padding: {number}) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ 1, 2, 3 })
local out = F.circular_pad(x, { 2, 1 })
print(table.concat(out.shape, " ")) -- 6
print(table.concat(out:to_table(), " ")) -- 2 3 1 2 3 1
```

:::warning[Gotcha]

- This form raises on a grad-tracking input because it has no backward rule.

:::

:::note[Notes]

- Circular padding wraps with modulo arithmetic, so it works for any padding width.
- `padding` uses the same last-dimension-first pair order as `pad`.

:::

## Combine the methods

The recipes below mix methods from this page. That is fine here because each method above was already explained alone.

### Recipe: convolution then average pooling

```lua
local F = LewaTorch.NN.Functional
local input = LewaTorch.tensor({
    { { { 1, 2, 3, 4 }, { 5, 6, 7, 8 }, { 9, 10, 11, 12 }, { 13, 14, 15, 16 } } },
})
local weight = LewaTorch.tensor({
    { { { 1, 0 }, { 0, 1 } } },
    { { { 1, 1 }, { 1, 1 } } },
})
local conv = F.conv2d(input, weight, nil, 2)
print(table.concat(conv.shape, " ")) -- 1 2 2 2
local pooled = F.avg_pool2d(conv, 2, 2)
print(table.concat(pooled.shape, " ")) -- 1 2 1 1
```

### Recipe: sequence convolution then a linear projection

```lua
local F = LewaTorch.NN.Functional
local signal = LewaTorch.tensor({ { { 1, 2, 3, 4 } } })
local filter = LewaTorch.tensor({ { { 1, 1 } }, { { 1, -1 } } })
local features = F.conv1d(signal, filter, nil, 1)
print(table.concat(features.shape, " ")) -- 1 2 3
local weight = LewaTorch.tensor({ { 1, 0 }, { 2, 1 }, { 0, 1 } })
local scores = F.linear(features, weight)
print(table.concat(scores.shape, " ")) -- 1 2 2
```

`F.linear` treats every dimension before the last one as rows, so it accepts the `{1, 2, 3}` convolution result and maps the last size `3` to `2`.

### Recipe: pad, convolve, then pool

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local padded = F.constant_pad(image, { 1, 1, 1, 1 }, 0)
print(table.concat(padded.shape, " ")) -- 1 1 4 4
local weight = LewaTorch.tensor({ { { { 1, 1 }, { 1, 1 } } } })
local edges = F.conv2d(padded, weight)
print(table.concat(edges.shape, " ")) -- 1 1 3 3
local pooled = F.max_pool2d(edges, { 3, 3 })
print(table.concat(pooled.shape, " ")) -- 1 1 1 1
```

### Recipe: single lookup and bag lookup on one table

```lua
local F = LewaTorch.NN.Functional
local D = LewaTorch.Enums.DType
local weight = LewaTorch.tensor({ { 1, 0 }, { 0, 1 }, { 2, 2 } })
local ids = LewaTorch.tensor({ 2, 3 }, { 2 }, nil, D.Int64)
local rows = F.embedding(weight, ids)
print(table.concat(rows.shape, " ")) -- 2 2
local allIds = LewaTorch.tensor({ 1, 2, 3 }, { 3 }, nil, D.Int64)
local offsets = LewaTorch.tensor({ 0, 2 }, { 2 }, nil, D.Int64)
local bags = F.embedding_bag(allIds, weight, offsets)
print(table.concat(bags.shape, " ")) -- 2 2
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `conv2d only supports groups=1 for now` | A `groups` value other than `1` was passed to a convolution. | Leave `groups` as `nil` or `1`. |
| Channel mismatch in a convolution | A transposed-convolution weight was used for a normal convolution, or the reverse. | Normal: `{C_out, C_in, K...}`. Transposed: `{C_in, C_out, K...}`. |
| `max_pool2d dilation not supported` or `ceilMode not supported` | `dilation` was passed, or `ceilMode = true`. | Leave `dilation` as `nil` and do not enable ceil mode. |
| `embedding` returns an error for index `0` | Embedding indices are 1-based, but `embedding_bag` offsets are 0-based. | Start embedding indices at `1`; start offsets at `0`. |
| `adaptive_avg_pool2d` rejects a number for `outputSize` | 2-D adaptive pooling wants a `{height, width}` table. | Pass `{ 1, 1 }`, not `1`. |
| Gradient is `nil` after `lp_pool`, `embedding_bag`, `max_unpool`, `fractional_max_pool`, or `adaptive_*_pool` | These functions do not record autograd history. | Use a module layer or a differentiable operation if you need gradients. |
| `pad` raises for a grad-tracking input | A non-constant mode was used with an input that requires grad. | Use `constant` mode, or call `:detach()` first. |
| Padding lands on the wrong dimension | The padding list is last-dimension-first. | Put the last dimension's pair first: `{ left, right, top, bottom }`. |
| `constant_pad` has no value in a call | The wrapper expects `value` as its third argument. | Pass the fill value explicitly, for example `0`. |

## Next steps

- [Neural Network Functions overview](./nn.md)
- [Functional vision helpers](./nn-functional-vision.md)
- [Activation functions](./nn-activations.md)
- [Modules for convolution and sequence layers](./modules-conv-sequence.md)
- [Tensors](./tensors.md)
