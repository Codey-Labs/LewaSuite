---
description: "Use LewaTorch convolution, pooling, padding, resampling, recurrent, attention, transformer, and lazy layer modules, one class at a time."
---

# Convolution, Sequence, and Attention Modules

This page covers the layer classes in `LewaTorch.Modules` that work on grids, images, sequences, and attention. Each class has its own subsection. The subsection explains what the class does, how to build it, how to call it, and the mistakes to avoid.

Read [Modules](./modules.md) first for the base `Module` methods: `module(input)`, `module:parameters()`, `module:train()`, `module:eval()`, and `module:state_dict()`. The core layers (`Linear`, `Embedding`, activation layers, dropout layers, and normalization layers) are on the [Core layers](./modules-layers.md) page. Loss modules are in [Losses](./nn-losses.md).

:::info[Script setup]

Every example assumes these lines at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
local Modules = LewaTorch.Modules
```

:::

New to these ideas? Read the short primers below first.

## Plain-language primers

### What a convolution does

A tensor with shape `{N, C, H, W}` holds a batch of `N` images. Each image has `C` channels (for example red, green, and blue), and a height `H` and width `W`. A convolution layer slides a small window (the **kernel**) over the image. At each position, the layer multiplies the numbers under the window by a small grid of weights and adds them up. The result is a new image that marks where each pattern matched. A **stride** is the step size of the window. **Padding** adds extra numbers around the border.

### What pooling does

A pooling layer shrinks a grid. A max pool keeps the largest number in each window. An average pool keeps the mean of each window. Shrinking makes the grid smaller and keeps the strongest signals.

### What a sequence model does

A sequence is a list of steps, such as words in a sentence or frames in a video. A tensor with shape `{B, T, E}` holds a batch of `B` sequences, each with `T` steps, and each step is a list of `E` numbers (the features). Recurrent layers such as `RNN` and `LSTM` read the steps in order and keep a short memory of what they have seen. Attention layers let each step look at other steps.

### What padding means

Padding adds numbers around the edge of a tensor. `ZeroPad` and `ConstantPad` add a fixed number (usually `0`). `ReflectionPad` copies a mirror of the edge. `ReplicationPad` copies the edge value. `CircularPad` wraps around from the other side.

## Which class should I use?

| Goal | Class |
| --- | --- |
| Find patterns in a 1-D sequence | [Conv1d](#conv1d) |
| Find patterns in a 2-D image | [Conv2d](#conv2d) |
| Find patterns in a 3-D volume | [Conv3d](#conv3d) |
| Grow an image with learned weights | [ConvTranspose2d](#convtranspose2d) |
| Shrink a grid by keeping the maximum | [MaxPool1d](#maxpool1d), [MaxPool2d](#maxpool2d), [MaxPool3d](#maxpool3d) |
| Shrink a grid by taking the mean | [AvgPool1d](#avgpool1d), [AvgPool2d](#avgpool2d), [AvgPool3d](#avgpool3d) |
| Shrink a grid to an exact size | [AdaptiveAvgPool1d](#adaptiveavgpool1d), [AdaptiveAvgPool2d](#adaptiveavgpool2d), [AdaptiveAvgPool3d](#adaptiveavgpool3d), [AdaptiveMaxPool2d](#adaptivemaxpool2d) |
| Shrink with an Lp norm | [LPPool1d](#lppool1d), [LPPool2d](#lppool2d), [LPPool3d](#lppool3d) |
| Undo a max pool | [MaxUnpool1d](#maxunpool1d), [MaxUnpool2d](#maxunpool2d), [MaxUnpool3d](#maxunpool3d) |
| Resize an image tensor | [UpsamplingNearest2d](#upsamplingnearest2d), [UpsamplingBilinear2d](#upsamplingbilinear2d), [Upsample](#upsample) |
| Move channels into pixels or back | [PixelShuffle](#pixelshuffle), [PixelUnshuffle](#pixelunshuffle) |
| Cut an image into patches or rebuild it | [Unfold](#unfold), [Fold](#fold) |
| Add a border around a tensor | [ZeroPad1d](#zeropad1d), [ZeroPad2d](#zeropad2d), [ZeroPad3d](#zeropad3d), [ConstantPad1d](#constantpad1d), [ConstantPad2d](#constantpad2d), [ConstantPad3d](#constantpad3d), [ReflectionPad1d](#reflectionpad1d), [ReflectionPad2d](#reflectionpad2d), [ReflectionPad3d](#reflectionpad3d), [ReplicationPad1d](#replicationpad1d), [ReplicationPad2d](#replicationpad2d), [ReplicationPad3d](#replicationpad3d), [CircularPad1d](#circularpad1d), [CircularPad2d](#circularpad2d), [CircularPad3d](#circularpad3d) |
| Read a sequence step by step | [RNN](#rnn), [GRU](#gru), [LSTM](#lstm) |
| Read one sequence step | [RNNCell](#rnncell), [GRUCell](#grucell), [LSTMCell](#lstmcell) |
| Let steps look at each other | [MultiheadAttention](#multiheadattention), [CrossAttention](#crossattention) |
| Build a transformer block or stack | [TransformerEncoderLayer](#transformerencoderlayer), [TransformerDecoderLayer](#transformerdecoderlayer), [TransformerEncoder](#transformerencoder), [TransformerDecoder](#transformerdecoder), [GPTBlock](#gptblock) |
| Build a layer without naming its input size | [LazyLinear](#lazylinear), [LazyConv1d](#lazyconv1d), [LazyConv2d](#lazyconv2d), [LazyConv3d](#lazyconv3d) |

## Convolution layers

### Conv1d

**Use case:** Find local patterns along one line of numbers, such as a short sequence of sensor values.

`Conv1d` reads a tensor with shape `{N, C_in, L}` and returns `{N, C_out, L_out}`. It holds a `weight` tensor with shape `{C_out, C_in / groups, K}` and an optional `bias` tensor with shape `{C_out}`. Weight values start small and random. Bias starts at zero. Both have `requires_grad = true`.

```text
Modules.Conv1d.new(in_channels, out_channels, kernel_size, stride?, padding?, dilation?, groups?, useBias?, padding_mode?) -> Conv1d
conv(input) -> Tensor
```

```lua
local conv = Modules.Conv1d.new(1, 2, 3)
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 } } }) -- shape 1 1 4
local out = conv(x)
print(table.concat(out.shape, " ")) -- 1 2 2
```

:::warning[Gotchas]

- Only `groups = 1` works with the current kernels. Any other value raises an error when the layer runs.
- `padding_mode` is stored but not used by the forward pass. Use [Functional.pad](./nn-functional-conv-pool.md#padinput-padding-mode-value) or a padding module if you need another mode.
- The input channels must match the number of channels in `weight`.

:::

:::note[Note]

- `kernel_size`, `stride`, and `padding` can be one number or a table with one entry.

:::

### Conv2d

**Use case:** Find patterns in an image, such as edges, corners, or textures.

`Conv2d` reads a tensor with shape `{N, C_in, H, W}` and returns `{N, C_out, H_out, W_out}`. It holds a `weight` tensor with shape `{C_out, C_in, K, K}` and an optional `bias` tensor with shape `{C_out}`. Weight values start random in a scaled range. Bias starts at zero.

```text
Modules.Conv2d.new(in_channels, out_channels, kernel_size, stride?, padding?, useBias?, rng?) -> Conv2d
conv(input) -> Tensor
```

```lua
local conv = Modules.Conv2d.new(1, 2, 3, 1, 1)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = conv(x)
print(table.concat(out.shape, " ")) -- 1 2 2 2
```

:::tip[Tip]

- Use `padding = 1` with a `kernel_size = 3` to keep the height and width the same.

:::

:::warning[Gotchas]

- `kernel_size`, `stride`, and `padding` must be single whole numbers. A table raises an error.
- There is no dilation, group, or padding-mode argument. Use [Functional.conv2d](./nn-functional-conv-pool.md#conv2dinput-weight-bias) if you need those.

:::

:::note[Note]

- `rng` is an optional function that returns a number in `[0, 1)`. It replaces `math.random` during weight setup.

:::

### Conv3d

**Use case:** Find patterns in a volume, such as a short video or a stack of scan slices.

`Conv3d` reads a tensor with shape `{N, C_in, D, H, W}` and returns `{N, C_out, D_out, H_out, W_out}`. It holds a `weight` tensor with shape `{C_out, C_in / groups, KD, KH, KW}` and an optional `bias` tensor with shape `{C_out}`.

```text
Modules.Conv3d.new(in_channels, out_channels, kernel_size, stride?, padding?, dilation?, groups?, useBias?, padding_mode?) -> Conv3d
conv(input) -> Tensor
```

```lua
local conv = Modules.Conv3d.new(1, 1, 2)
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } }) -- shape 1 1 2 2 2
local out = conv(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
```

:::warning[Gotchas]

- Only `groups = 1` is supported by the kernels.
- `padding_mode` is stored but not used by the forward pass.

:::

:::note[Note]

- `kernel_size` can be a table `{KD, KH, KW}`. `stride`, `padding`, and `dilation` accept a number or a table of three numbers.

:::

### ConvTranspose2d

**Use case:** Grow an image with learned weights, for example in an image generator.

`ConvTranspose2d` reads `{N, C_in, H, W}` and returns `{N, C_out, H_out, W_out}`. The output side is `(in - 1) * stride - 2 * padding + dilation * (K - 1) + output_padding + 1`. The `weight` tensor has shape `{C_in, C_out / groups, KH, KW}`. The channel order is the reverse of `Conv2d`.

```text
Modules.ConvTranspose2d.new(in_channels, out_channels, kernel_size, stride?, padding?, output_padding?, groups?, useBias?, dilation?, padding_mode?) -> ConvTranspose2d
conv(input) -> Tensor
```

```lua
local conv = Modules.ConvTranspose2d.new(1, 1, 2, 2)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = conv(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4
```

:::warning[Gotchas]

- `weight` is `{C_in, C_out, KH, KW}`, not `{C_out, C_in, KH, KW}`.
- Only `groups = 1` is supported.
- `padding_mode` is stored but not used by the forward pass.

:::

:::note[Note]

- `output_padding` only makes the output larger. Positions it adds stay zero.

:::

## Pooling layers

### MaxPool1d

**Use case:** Shrink a 1-D sequence by keeping the largest number in each window.

`MaxPool1d` reads `{N, C, L}` and returns `{N, C, L_out}`. Each window of `kernel_size` steps becomes one value: the maximum. By default the window moves by `kernel_size` steps.

```text
Modules.MaxPool1d.new(kernel_size, stride?, padding?, dilation?, return_indices?, ceil_mode?) -> MaxPool1d
pool(input) -> Tensor
```

```lua
local pool = Modules.MaxPool1d.new(2)
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 2
print(table.concat(out:to_table(), " ")) -- 2 4
```

:::warning[Gotchas]

- `return_indices = true` raises `MaxPool1d: return_indices=true is not supported`.
- `dilation` must stay at `1` and `ceil_mode` must stay `false`. The function behind this layer does not support them.

:::

:::note[Note]

- `stride` defaults to `kernel_size`.

:::

### MaxPool2d

**Use case:** Shrink an image feature map by keeping the largest number in each window.

`MaxPool2d` reads `{N, C, H, W}` and returns `{N, C, H_out, W_out}`. `kernel_size`, `stride`, and `padding` can be one number or a table `{height, width}`. `stride` defaults to `kernel_size`.

```text
Modules.MaxPool2d.new(kernel_size, stride?, padding?, dilation?, return_indices?, ceil_mode?) -> MaxPool2d
pool(input) -> Tensor
```

```lua
local pool = Modules.MaxPool2d.new(2, 2)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 4
```

:::warning[Gotchas]

- The layer accepts `return_indices` but the forward pass returns only the values.
- `dilation` must stay at `1` and `ceil_mode` must stay `false`. Other values raise errors in `max_pool2d`.

:::

### MaxPool3d

**Use case:** Shrink a 3-D feature volume by keeping the largest number in each window.

`MaxPool3d` reads `{N, C, D, H, W}` and returns `{N, C, D_out, H_out, W_out}`. `kernel_size`, `stride`, and `padding` accept one number or a table of three numbers.

```text
Modules.MaxPool3d.new(kernel_size, stride?, padding?, dilation?, return_indices?, ceil_mode?) -> MaxPool3d
pool(input) -> Tensor
```

```lua
local pool = Modules.MaxPool3d.new(2)
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 8
```

:::warning[Gotchas]

- `return_indices = true` raises an error. Use [FractionalMaxPool3d](#fractionalmaxpool3d) if you need indices.
- `dilation` must stay at `1` and `ceil_mode` must stay `false`.

:::

### AvgPool1d

**Use case:** Shrink a 1-D sequence by averaging each window.

`AvgPool1d` reads `{N, C, L}` and returns `{N, C, L_out}`. Each window of `kernel_size` steps becomes the mean of its values. `stride` defaults to `kernel_size`.

```text
Modules.AvgPool1d.new(kernel_size, stride?, padding?, dilation?, return_indices?, ceil_mode?) -> AvgPool1d
pool(input) -> Tensor
```

```lua
local pool = Modules.AvgPool1d.new(2)
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 2
print(table.concat(out:to_table(), " ")) -- 1.5 3.5
```

:::warning[Gotchas]

- The padded zeros always count in the divisor. The layer always passes `count_include_pad = true`.
- `dilation` and `return_indices` are accepted by the constructor but not used.
- `ceil_mode = true` raises `avg_pool1d ceilMode not supported`.

:::

### AvgPool2d

**Use case:** Shrink an image feature map by averaging each window.

`AvgPool2d` reads `{N, C, H, W}` and returns `{N, C, H_out, W_out}`. `kernel_size`, `stride`, and `padding` accept one number or two numbers.

```text
Modules.AvgPool2d.new(kernel_size, stride?, padding?, ceil_mode?, count_include_pad?, divisor_override?) -> AvgPool2d
pool(input) -> Tensor
```

```lua
local pool = Modules.AvgPool2d.new(2)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 2.5
```

:::warning[Gotchas]

- `count_include_pad` defaults to `true`, so padded zeros count in the divisor. Pass `false` to divide only by real input values.
- `divisor_override` is accepted but not used by the forward pass.
- `ceil_mode = true` raises `avg_pool2d ceilMode not supported`.

:::

### AvgPool3d

**Use case:** Shrink a 3-D feature volume by averaging each window.

`AvgPool3d` reads `{N, C, D, H, W}` and returns `{N, C, D_out, H_out, W_out}`. `kernel_size`, `stride`, and `padding` accept one number or a table of three numbers.

```text
Modules.AvgPool3d.new(kernel_size, stride?, padding?, dilation?, return_indices?, ceil_mode?) -> AvgPool3d
pool(input) -> Tensor
```

```lua
local pool = Modules.AvgPool3d.new(2)
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 4.5
```

:::warning[Gotchas]

- The padded zeros always count in the divisor.
- `ceil_mode = true` raises `avg_pool3d ceilMode not supported`.
- `dilation` and `return_indices` are accepted but not used.

:::

### AdaptiveAvgPool1d

**Use case:** Shrink a 1-D sequence to an exact output length, no matter what the input length is.

`AdaptiveAvgPool1d` reads `{N, C, L}` and returns `{N, C, output_size}`. The input is split into `output_size` regions and each region becomes its mean.

```text
Modules.AdaptiveAvgPool1d.new(output_size) -> AdaptiveAvgPool1d
pool(input) -> Tensor
```

```lua
local pool = Modules.AdaptiveAvgPool1d.new(2)
local x = LewaTorch.tensor({ { { 1, 2, 3, 4, 5, 6 } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 2
print(table.concat(out:to_table(), " ")) -- 2 5
```

:::warning[Gotchas]

- `output_size` must be a positive whole number.
- This layer does not record gradients. Use it for inference or preprocessing.

:::

### AdaptiveAvgPool2d

**Use case:** Resize a 2-D feature map to a fixed height and width before a linear layer.

`AdaptiveAvgPool2d` reads `{N, C, H, W}` and returns `{N, C, outH, outW}`. `output_size` can be a number (used for both sides) or a table `{outH, outW}`.

```text
Modules.AdaptiveAvgPool2d.new(output_size: number | {number}) -> AdaptiveAvgPool2d
pool(input) -> Tensor
```

```lua
local pool = Modules.AdaptiveAvgPool2d.new({ 1, 1 })
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 2.5
```

:::warning[Gotcha]

- The input must be 4-D. The layer does not record gradients.

:::

:::note[Note]

- A plain number is turned into `{ number, number }` for you.

:::

### AdaptiveAvgPool3d

**Use case:** Resize a 3-D feature volume to a fixed depth, height, and width.

`AdaptiveAvgPool3d` reads `{N, C, D, H, W}` and returns `{N, C, outD, outH, outW}`. Pass `output_size` as a table of three numbers.

```text
Modules.AdaptiveAvgPool3d.new(output_size) -> AdaptiveAvgPool3d
pool(input) -> Tensor
```

```lua
local pool = Modules.AdaptiveAvgPool3d.new({ 1, 1, 1 })
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 4.5
```

:::warning[Gotchas]

- Pass a table with three entries. Check that your table has one entry per spatial side.
- The input must be 5-D. The layer does not record gradients.

:::

### AdaptiveMaxPool2d

**Use case:** Resize a 2-D feature map to a fixed size while keeping the largest value in each region.

`AdaptiveMaxPool2d` reads `{N, C, H, W}` and returns `{N, C, outH, outW}`. `output_size` can be a number or a table `{outH, outW}`.

```text
Modules.AdaptiveMaxPool2d.new(output_size: number | {number}) -> AdaptiveMaxPool2d
pool(input) -> Tensor
```

```lua
local pool = Modules.AdaptiveMaxPool2d.new({ 1, 1 })
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 4
```

:::warning[Gotchas]

- There is no `AdaptiveMaxPool1d` or `AdaptiveMaxPool3d` class. Call [Functional.adaptive_max_pool1d](./nn-functional-conv-pool.md#adaptive_max_pool1dinput-outputsize) or `Functional.adaptive_max_pool3d` directly.
- The layer returns only values. It does not return indices, and it does not record gradients.

:::

### MaxUnpool1d

**Use case:** Write pooled 1-D values back into a larger grid at the positions they came from.

`MaxUnpool1d` reads pooled values and a matching index tensor with shape `{N, C, L}`. It returns `{N, C, L_out}`. Values go to the 1-based positions in each output row. All other positions are `0`. Give `output_size` or give `kernel_size` (plus optional `stride` and `padding`).

```text
Modules.MaxUnpool1d.new(kernel_size, stride?, padding?, output_size?) -> MaxUnpool1d
unpool(input, indices, output_size?) -> Tensor
```

```lua
local unpool = Modules.MaxUnpool1d.new(2, 2, 0, 4)
local values = LewaTorch.tensor({ { { 5, 7 } } })
local indices = LewaTorch.tensor({ { { 1, 4 } } }, nil, nil, LewaTorch.Enums.DType.Int64)
local out = unpool(values, indices)
print(table.concat(out.shape, " ")) -- 1 1 4
print(table.concat(out:to_table(), " ")) -- 5 0 0 7
```

:::warning[Gotchas]

- `indices` must be an integer tensor. Each entry must be in `1 .. output_size`.
- The pool layers on this page do not return indices. Use [FractionalMaxPool2d](#fractionalmaxpool2d) with `return_indices = true`, or build the index tensor yourself.
- An out-of-range index raises `max_unpool1d: index out of range`.

:::

### MaxUnpool2d

**Use case:** Write pooled 2-D values back into a larger grid at the positions they came from.

`MaxUnpool2d` reads pooled values and indices with shape `{N, C, H, W}` and returns `{N, C, H_out, W_out}`. Values go to the 1-based positions in each output plane. All other positions are `0`.

```text
Modules.MaxUnpool2d.new(kernel_size, stride?, padding?, output_size?) -> MaxUnpool2d
unpool(input, indices, output_size?) -> Tensor
```

```lua
local unpool = Modules.MaxUnpool2d.new(2, 2, 0, { 2, 2 })
local values = LewaTorch.tensor({ { { { 5 } } } })
local indices = LewaTorch.tensor({ { { { 4 } } } }, nil, nil, LewaTorch.Enums.DType.Int64)
local out = unpool(values, indices)
print(table.concat(out.shape, " ")) -- 1 1 2 2
print(table.concat(out:to_table(), " ")) -- 0 0 0 5
```

:::warning[Gotchas]

- `indices` must have the same shape as the pooled values.
- The layer does not record gradients.

:::

:::note[Note]

- `output_size` can be a table `{H, W}` or a plain number.

:::

### MaxUnpool3d

**Use case:** Write pooled 3-D values back into a larger volume at the positions they came from.

`MaxUnpool3d` reads pooled values and indices with shape `{N, C, D, H, W}` and returns `{N, C, D_out, H_out, W_out}`. Values go to the 1-based positions in each output volume. All other positions are `0`.

```text
Modules.MaxUnpool3d.new(kernel_size, stride?, padding?, output_size?) -> MaxUnpool3d
unpool(input, indices, output_size?) -> Tensor
```

```lua
local unpool = Modules.MaxUnpool3d.new(2, 2, 0, { 2, 2, 2 })
local values = LewaTorch.tensor({ { { { { 5 } } } } }) -- shape 1 1 1 1 1
local indices = LewaTorch.tensor({ { { { { 8 } } } } }, nil, nil, LewaTorch.Enums.DType.Int64)
local out = unpool(values, indices)
print(table.concat(out.shape, " ")) -- 1 1 2 2 2
print(table.concat(out:to_table(), " ")) -- 0 0 0 0 0 0 0 5
```

:::warning[Gotchas]

- Use 1-based indices inside each output volume.
- The layer does not record gradients.

:::

:::note[Note]

- `output_size` can be a table `{D, H, W}` or a plain number.

:::

### LPPool1d

**Use case:** Pool a sequence with an Lp norm instead of a plain sum or mean. Larger `norm_type` gives more weight to large values.

`LPPool1d` reads `{N, C, L}` and returns `{N, C, L_out}`. Each window value is `(|v1|^p + |v2|^p + ...)^(1/p)`, where `p` is `norm_type`.

```text
Modules.LPPool1d.new(norm_type, kernel_size, stride?, ceil_mode?) -> LPPool1d
pool(input) -> Tensor
```

```lua
local pool = Modules.LPPool1d.new(2, 2)
local x = LewaTorch.tensor({ { { 3, 4, 0, 0 } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 2
print(table.concat(out:to_table(), " ")) -- 5 0
```

:::warning[Gotchas]

- `norm_type` must be positive. Use `math.huge` for the maximum value in each window.
- The layer does not record gradients.

:::

:::note[Note]

- `stride` defaults to `kernel_size`.

:::

### LPPool2d

**Use case:** Pool a 2-D grid with an Lp norm, such as root-sum-square energy.

`LPPool2d` reads `{N, C, H, W}` and returns `{N, C, H_out, W_out}`. `kernel_size` and `stride` accept one number or `{height, width}`.

```text
Modules.LPPool2d.new(norm_type, kernel_size, stride?, ceil_mode?) -> LPPool2d
pool(input) -> Tensor
```

```lua
local pool = Modules.LPPool2d.new(2, { 2, 2 })
local x = LewaTorch.tensor({ { { { 3, 0 }, { 4, 0 } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 5
```

:::tip[Tip]

- Use `math.huge` for `norm_type` to get the maximum absolute value in each window.

:::

:::warning[Gotcha]

- The layer does not record gradients.

:::

:::note[Note]

- `ceil_mode = true` lets the last window extend past the edge.

:::

### LPPool3d

**Use case:** Pool a 3-D volume with an Lp norm.

`LPPool3d` reads `{N, C, D, H, W}` and returns `{N, C, D_out, H_out, W_out}`. `kernel_size` and `stride` accept one number or a table of three numbers.

```text
Modules.LPPool3d.new(norm_type, kernel_size, stride?, ceil_mode?) -> LPPool3d
pool(input) -> Tensor
```

```lua
local pool = Modules.LPPool3d.new(2, { 2, 2, 2 })
local x = LewaTorch.tensor({ { { { { 3, 4 }, { 0, 0 } }, { { 0, 0 }, { 0, 0 } } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
print(table.concat(out:to_table(), " ")) -- 5
```

:::warning[Gotcha]

- The layer does not record gradients.

:::

:::note[Notes]

- `stride` defaults to `kernel_size`.
- `ceil_mode = true` lets the last window extend past the edge.

:::

### FractionalMaxPool2d

**Use case:** Shrink a 2-D grid where window placement varies at random.

`FractionalMaxPool2d` reads `{N, C, H, W}` and returns `{N, C, H_out, W_out}`. Give `output_size` or `output_ratio`. `kernel_size` accepts one number or `{height, width}`.

```text
Modules.FractionalMaxPool2d.new(kernel_size, output_size?, output_ratio?, return_indices?) -> FractionalMaxPool2d
pool(input) -> Tensor
```

```lua
local pool = Modules.FractionalMaxPool2d.new(2, { 1, 1 })
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1
```

:::tip[Tip]

- Window starts use `math.random`. Call `LewaTorch.seed(n)` first when you need repeatable output.

:::

:::warning[Gotcha]

- `kernel_size` must not exceed the input side. The layer does not record gradients.

:::

:::note[Note]

- If `return_indices` is `true`, the layer returns two values: `out, indices`.

:::

### FractionalMaxPool3d

**Use case:** Shrink a 3-D volume where window placement varies at random.

`FractionalMaxPool3d` reads `{N, C, D, H, W}` and returns `{N, C, D_out, H_out, W_out}`. `kernel_size`, `output_size`, and `output_ratio` accept one number or a table of three numbers.

```text
Modules.FractionalMaxPool3d.new(kernel_size, output_size?, output_ratio?, return_indices?) -> FractionalMaxPool3d
pool(input) -> Tensor
```

```lua
local pool = Modules.FractionalMaxPool3d.new(2, { 1, 1, 1 })
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } })
local out = pool(x)
print(table.concat(out.shape, " ")) -- 1 1 1 1 1
```

:::tip[Tip]

- Window starts use `math.random`. Seed first for repeatable output.

:::

:::warning[Gotcha]

- The layer does not record gradients.

:::

:::note[Note]

- If `return_indices` is `true`, the layer returns `out, indices`.

:::

## Resampling and layout layers

### PixelShuffle

**Use case:** Move groups of channels into the height and width of an image, so a layer can enlarge an image without a separate resize step.

`PixelShuffle` reads `{N, C_in, H, W}` and returns `{N, C_in / (r * r), H * r, W * r}`, where `r` is `upscale_factor`.

```text
Modules.PixelShuffle.new(upscale_factor) -> PixelShuffle
layer(input) -> Tensor
```

```lua
local layer = Modules.PixelShuffle.new(2)
local x = LewaTorch.tensor({ { { { 1 } }, { { 2 } }, { { 3 } }, { { 4 } } } }) -- shape 1 4 1 1
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 2 2
```

:::warning[Gotchas]

- The channel count must divide by `upscale_factor * upscale_factor`.
- Input must be 4-D.

:::

### PixelUnshuffle

**Use case:** Reverse `PixelShuffle`: move blocks of pixels back into channels.

`PixelUnshuffle` reads `{N, C_in, H, W}` and returns `{N, C_in * (r * r), H / r, W / r}`.

```text
Modules.PixelUnshuffle.new(downscale_factor) -> PixelUnshuffle
layer(input) -> Tensor
```

```lua
local layer = Modules.PixelUnshuffle.new(2)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 4 1 1
```

:::warning[Gotchas]

- The height and width must divide by `downscale_factor`.
- Input must be 4-D.

:::

### Unfold

**Use case:** Cut a 4-D image into overlapping patches, with each patch as one row.

`Unfold` reads `{N, C, H, W}` and returns `{N, C * kH * kW, L}`, where `L` is the number of patch positions. The arguments accept a number or a table of two numbers. Defaults: `dilation = 1`, `padding = 0`, `stride = 1`.

```text
Modules.Unfold.new(kernel_size, dilation?, padding?, stride?) -> Unfold
layer(input) -> Tensor
```

```lua
local layer = Modules.Unfold.new(2)
local image = LewaTorch.tensor({ { { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } } } }) -- shape 1 1 3 3
local patches = layer(image)
print(table.concat(patches.shape, " ")) -- 1 4 4
```

:::warning[Gotchas]

- Input must be 4-D.
- The result has no gradient history.

:::

### Fold

**Use case:** Add patch rows back into one image, reversing `Unfold`.

`Fold` reads `{N, C * kH * kW, L}` and returns `{N, C, H_out, W_out}`. Give `output_size` as `{H_out, W_out}` and `kernel_size` as the patch size. Where patches overlap, their values are added.

```text
Modules.Fold.new(output_size, kernel_size, dilation?, padding?, stride?) -> Fold
layer(input) -> Tensor
```

```lua
local layer = Modules.Fold.new({ 2, 2 }, 1)
local rows = LewaTorch.tensor({ { { 1, 2, 3, 4 } } }) -- shape 1 1 4
local out = layer(rows)
print(table.concat(out.shape, " ")) -- 1 1 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotchas]

- Input must be 3-D. The last size `L` must match the number of patch positions.
- The result has no gradient history.

:::

### UpsamplingNearest2d

**Use case:** Enlarge a 2-D grid by copying the nearest input value. Fast and simple.

`UpsamplingNearest2d` reads `{N, C, H, W}` and returns `{N, C, outH, outW}` with the `size` you pass. You must pass a size table to the constructor.

```text
Modules.UpsamplingNearest2d.new(size: {number}) -> UpsamplingNearest2d
layer(input) -> Tensor
```

```lua
local layer = Modules.UpsamplingNearest2d.new({ 4, 4 })
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4
```

:::warning[Gotchas]

- The size must be a table with two entries. A single number raises `interpolate: size must have 2 entries`.
- If you omit `size`, the forward pass raises `UpsamplingNearest2d: size must be specified`.
- The result has no gradient history.

:::

### UpsamplingBilinear2d

**Use case:** Enlarge a 2-D grid with smooth blending between values.

`UpsamplingBilinear2d` reads `{N, C, H, W}` and returns `{N, C, outH, outW}`. It uses bilinear interpolation with `align_corners = true`.

```text
Modules.UpsamplingBilinear2d.new(size: {number}) -> UpsamplingBilinear2d
layer(input) -> Tensor
```

```lua
local layer = Modules.UpsamplingBilinear2d.new({ 4, 4 })
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4
```

:::warning[Gotchas]

- The size must be a table with two entries.
- If you omit `size`, the forward pass raises `UpsamplingBilinear2d: size must be specified`.
- The result has no gradient history.

:::

### Upsample

**Use case:** Resize an image with one module that picks the mode by name.

`Upsample` reads a 4-D image `{N, C, H, W}` and returns `{N, C, outH, outW}` with the `size` you pass. A single number means the same height and width. A table can hold `{H, W}` (a missing second entry copies the first). `mode` defaults to `"nearest"`. `opts` can hold `{ align_corners = true }`.

```text
Modules.Upsample.new(size, mode?, opts?) -> Upsample
layer(input) -> Tensor
```

```lua
local layer = Modules.Upsample.new(4, "nearest")
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4
```

:::warning[Gotchas]

- `Upsample` calls `NN.Image.interpolate`, which keeps gradients for its modes. `Functional.interpolate` does not.
- The mode must be valid for `NN.Image.interpolate`, for example `"nearest"`, `"bilinear"`, `"bicubic"`, or `"area"`.
- Input must be 4-D.

:::

## Padding layers

The padding size list uses the last dimension first, for example `{left, right, top, bottom}`. A single number pads every side with that value. `ReflectionPad`, `ReplicationPad`, and `CircularPad` raise when the input needs gradients; detach the input first.

### ZeroPad1d

**Use case:** Add zeros to both ends of a 1-D tensor.

`ZeroPad1d` calls `Functional.pad(input, padding, "constant", 0)`. Give a number or a table with exactly two entries `{left, right}`.

```text
Modules.ZeroPad1d.new(padding) -> ZeroPad1d
layer(input) -> Tensor
```

```lua
local layer = Modules.ZeroPad1d.new(1)
local x = LewaTorch.tensor({ { { 1, 2 } } }) -- shape 1 1 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4
print(table.concat(out:to_table(), " ")) -- 0 1 2 0
```

:::warning[Gotcha]

- A table must have exactly two entries. Other lengths raise `ZeroPad1d: padding must be a number or a table of 2 entries`.

:::

:::note[Note]

- This layer records gradients because it uses the constant mode.

:::

### ZeroPad2d

**Use case:** Add a zero border around a 2-D image tensor.

`ZeroPad2d` calls `Functional.pad(input, padding, "constant", 0)`. Give a number, `{left, right, top, bottom}`, `{pad}`, or `{horizontal, vertical}`.

```text
Modules.ZeroPad2d.new(padding) -> ZeroPad2d
layer(input) -> Tensor
```

```lua
local layer = Modules.ZeroPad2d.new(1)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4
```

:::tip[Tip]

- A table of two entries is read as `{horizontal, vertical}` and expanded to `{h, h, v, v}`. Use four entries when each side differs.

:::

:::note[Note]

- This layer records gradients.

:::

### ZeroPad3d

**Use case:** Add zeros around a 3-D volume.

`ZeroPad3d` calls `Functional.pad(input, padding, "constant", 0)`. Give a number or a table with exactly six entries.

```text
Modules.ZeroPad3d.new(padding) -> ZeroPad3d
layer(input) -> Tensor
```

```lua
local layer = Modules.ZeroPad3d.new(1)
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } }) -- shape 1 1 2 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4 4
```

:::warning[Gotcha]

- A table must have exactly six entries.

:::

:::note[Note]

- This layer records gradients.

:::

### ConstantPad1d

**Use case:** Add a chosen number to both ends of a 1-D tensor.

`ConstantPad1d` calls `Functional.pad(input, padding, "constant", value)`. `value` defaults to `0`.

```text
Modules.ConstantPad1d.new(padding, value?) -> ConstantPad1d
layer(input) -> Tensor
```

```lua
local layer = Modules.ConstantPad1d.new(1, 5)
local x = LewaTorch.tensor({ { { 1, 2 } } }) -- shape 1 1 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4
print(table.concat(out:to_table(), " ")) -- 5 1 2 5
```

:::note[Notes]

- The list `{left, right}` pads the two ends with separate amounts.
- This layer records gradients.

:::

### ConstantPad2d

**Use case:** Add a chosen number around a 2-D tensor.

`ConstantPad2d` calls `Functional.pad(input, padding, "constant", value)`. `value` defaults to `0`.

```text
Modules.ConstantPad2d.new(padding, value?) -> ConstantPad2d
layer(input) -> Tensor
```

```lua
local layer = Modules.ConstantPad2d.new(1, 0)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4
```

:::note[Notes]

- A table of two entries is read as `{horizontal, vertical}`.
- This layer records gradients.

:::

### ConstantPad3d

**Use case:** Add a chosen number around a 3-D volume.

`ConstantPad3d` calls `Functional.pad(input, padding, "constant", value)`. `value` defaults to `0`.

```text
Modules.ConstantPad3d.new(padding, value?) -> ConstantPad3d
layer(input) -> Tensor
```

```lua
local layer = Modules.ConstantPad3d.new(1, 0)
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } }) -- shape 1 1 2 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4 4
```

:::tip[Tip]

- A table of two entries is expanded to `{horizontal, horizontal, vertical, vertical, vertical, vertical}`. Use six entries for exact control.

:::

:::note[Note]

- This layer records gradients.

:::

### ReflectionPad1d

**Use case:** Pad a sequence by mirroring values near the edge, without repeating the edge value.

`ReflectionPad1d` calls `Functional.pad(input, padding, "reflect")`. `padding` is a number or a table `{left, right}`.

```text
Modules.ReflectionPad1d.new(padding) -> ReflectionPad1d
layer(input) -> Tensor
```

```lua
local layer = Modules.ReflectionPad1d.new(1)
local x = LewaTorch.tensor({ { { 1, 2, 3 } } }) -- shape 1 1 3
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 5
print(table.concat(out:to_table(), " ")) -- 2 1 2 3 2
```

:::warning[Gotchas]

- Reflection padding raises on an input that needs gradients. Detach the input first.
- Each pad amount must be smaller than the matching input side.

:::

### ReflectionPad2d

**Use case:** Mirror the edges of an image tensor.

`ReflectionPad2d` calls `Functional.pad(input, padding, "reflect")`. `padding` is a number, `{left, right, top, bottom}`, `{pad}`, or `{horizontal, vertical}`.

```text
Modules.ReflectionPad2d.new(padding) -> ReflectionPad2d
layer(input) -> Tensor
```

```lua
local layer = Modules.ReflectionPad2d.new(1)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4
```

:::warning[Gotchas]

- Reflection padding raises on an input that needs gradients.
- Each pad amount must be smaller than the matching input side.

:::

### ReflectionPad3d

**Use case:** Mirror the edges of a 3-D volume.

`ReflectionPad3d` calls `Functional.pad(input, padding, "reflect")`. `padding` is a number or a table of up to six entries.

```text
Modules.ReflectionPad3d.new(padding) -> ReflectionPad3d
layer(input) -> Tensor
```

```lua
local layer = Modules.ReflectionPad3d.new(1)
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } }) -- shape 1 1 2 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4 4
```

:::warning[Gotchas]

- Reflection padding raises on an input that needs gradients.
- Each pad amount must be smaller than the matching input side.

:::

### ReplicationPad1d

**Use case:** Pad a sequence by repeating the value at the edge.

`ReplicationPad1d` calls `Functional.pad(input, padding, "replicate")`. `padding` is a number or a table `{left, right}`.

```text
Modules.ReplicationPad1d.new(padding) -> ReplicationPad1d
layer(input) -> Tensor
```

```lua
local layer = Modules.ReplicationPad1d.new(1)
local x = LewaTorch.tensor({ { { 1, 2, 3 } } }) -- shape 1 1 3
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 5
print(table.concat(out:to_table(), " ")) -- 1 1 2 3 3
```

:::warning[Gotcha]

- Replication padding raises on an input that needs gradients.

:::

:::note[Note]

- The pad amounts have no size limit other than the size of the output.

:::

### ReplicationPad2d

**Use case:** Pad an image tensor by repeating edge values.

`ReplicationPad2d` calls `Functional.pad(input, padding, "replicate")`. `padding` is a number, `{left, right, top, bottom}`, `{pad}`, or `{horizontal, vertical}`.

```text
Modules.ReplicationPad2d.new(padding) -> ReplicationPad2d
layer(input) -> Tensor
```

```lua
local layer = Modules.ReplicationPad2d.new(1)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4
```

:::warning[Gotcha]

- Replication padding raises on an input that needs gradients.

:::

:::note[Note]

- The pad amount can be larger than the input side.

:::

### ReplicationPad3d

**Use case:** Pad a 3-D volume by repeating edge values.

`ReplicationPad3d` calls `Functional.pad(input, padding, "replicate")`. `padding` is a number or a table of up to six entries.

```text
Modules.ReplicationPad3d.new(padding) -> ReplicationPad3d
layer(input) -> Tensor
```

```lua
local layer = Modules.ReplicationPad3d.new(1)
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } }) -- shape 1 1 2 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4 4
```

:::warning[Gotcha]

- Replication padding raises on an input that needs gradients.

:::

:::note[Note]

- The pad amount can be larger than the input side.

:::

### CircularPad1d

**Use case:** Pad a sequence by wrapping values from the other end.

`CircularPad1d` calls `Functional.pad(input, padding, "circular")`. `padding` is a number or a table `{left, right}`.

```text
Modules.CircularPad1d.new(padding) -> CircularPad1d
layer(input) -> Tensor
```

```lua
local layer = Modules.CircularPad1d.new(1)
local x = LewaTorch.tensor({ { { 1, 2, 3 } } }) -- shape 1 1 3
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 5
print(table.concat(out:to_table(), " ")) -- 3 1 2 3 1
```

:::warning[Gotchas]

- Circular padding raises on an input that needs gradients.
- Each pad amount must not exceed the matching input side.

:::

### CircularPad2d

**Use case:** Pad an image tensor by wrapping values from opposite edges.

`CircularPad2d` calls `Functional.pad(input, padding, "circular")`. `padding` is a number, `{left, right, top, bottom}`, `{pad}`, or `{horizontal, vertical}`.

```text
Modules.CircularPad2d.new(padding) -> CircularPad2d
layer(input) -> Tensor
```

```lua
local layer = Modules.CircularPad2d.new(1)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4
```

:::warning[Gotchas]

- Circular padding raises on an input that needs gradients.
- Each pad amount must not exceed the matching input side.

:::

### CircularPad3d

**Use case:** Pad a 3-D volume by wrapping values from opposite sides.

`CircularPad3d` calls `Functional.pad(input, padding, "circular")`. `padding` is a number or a table of up to six entries.

```text
Modules.CircularPad3d.new(padding) -> CircularPad3d
layer(input) -> Tensor
```

```lua
local layer = Modules.CircularPad3d.new(1)
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } }) -- shape 1 1 2 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 1 4 4 4
```

:::warning[Gotchas]

- Circular padding raises on an input that needs gradients.
- Each pad amount must not exceed the matching input side.

:::

## Recurrent layers

### RNN

**Use case:** Read a sequence in order with a simple memory. Use it to learn a first sequence model or a baseline.

`RNN` reads a 3-D input and returns two values: `output, hN`. By default the input layout is `{batch, time, features}`. If you pass `batch_first = false`, the input is read as `{time, batch, features}`. The output is always `{batch, time, hidden_size * dirs}`. `hN` has shape `{num_layers * dirs, batch, hidden_size}`, where `dirs` is `2` for a bidirectional layer and `1` otherwise. The layer stores its weights as child `Linear` modules named `weight_ih_l1`, `weight_hh_l1`, and so on.

```text
Modules.RNN.new(input_size, hidden_size, num_layers?, nonlinearity?, useBias?, batch_first?, dropout?, bidirectional?) -> RNN
rnn(input, hx?) -> (Tensor, Tensor)
```

```lua
local rnn = Modules.RNN.new(2, 3)
local x = LewaTorch.tensor({ { { 1, 2 }, { 3, 4 }, { 5, 6 } } }) -- shape 1 3 2
local output, hN = rnn(x)
print(table.concat(output.shape, " ")) -- 1 3 3
print(table.concat(hN.shape, " ")) -- 1 1 3
```

:::warning[Gotcha]

- If you pass `hx`, it must have shape `{num_layers * dirs, batch, hidden_size}`.

:::

:::note[Notes]

- `nonlinearity` is `"tanh"` (default) or `"relu"`.
- `dropout` is a chance in `[0, 1)`. It applies only between layers and only in training mode.
- The `batch_first = false` path swaps the first two axes of the input for you. Outputs still use batch first.

:::

### GRU

**Use case:** Read a sequence with gate units that help the layer keep useful information for longer than a plain RNN.

`GRU` reads a 3-D input and returns `output, hN`. The default layout and the return shapes match [RNN](#rnn). The layer has no `nonlinearity` option. `bias` tensors are stored as `bias_ih_l1`, `bias_hh_l1`, and so on.

```text
Modules.GRU.new(input_size, hidden_size, num_layers?, useBias?, batch_first?, dropout?, bidirectional?) -> GRU
gru(input, hx?) -> (Tensor, Tensor)
```

```lua
local gru = Modules.GRU.new(2, 3)
local x = LewaTorch.tensor({ { { 1, 2 }, { 3, 4 } } }) -- shape 1 2 2
local output, hN = gru(x)
print(table.concat(output.shape, " ")) -- 1 2 3
print(table.concat(hN.shape, " ")) -- 1 1 3
```

:::warning[Gotcha]

- `hx` must have shape `{num_layers * dirs, batch, hidden_size}`.

:::

:::note[Notes]

- `useBias` defaults to `true`.
- `dropout` applies only between layers and only in training mode.
- With `batch_first = false`, the input layout is `{time, batch, features}`.

:::

### LSTM

**Use case:** Read a sequence with long and short memory. Use it when the order matters over many steps and a plain RNN forgets too fast.

`LSTM` reads a 3-D input `{batch, time, input_size}` and an optional state table `{ h = ..., c = ... }`. It returns a table `{ output, h, c }`. `output` has shape `{batch, time, hidden_size}`. `h` and `c` have shape `{batch, hidden_size}`. The layer is a single layer and uses batch-first layout. Its weights live in child `Linear` modules `w_ih` and `w_hh`.

```text
Modules.LSTM.new(input_size, hidden_size, useBias?) -> LSTM
lstm(input, state?) -> { output: Tensor, h: Tensor, c: Tensor }
```

```lua
local lstm = Modules.LSTM.new(2, 3)
local x = LewaTorch.tensor({ { { 1, 2 }, { 3, 4 } } }) -- shape 1 2 2
local result = lstm(x)
print(table.concat(result.output.shape, " ")) -- 1 2 3
print(table.concat(result.h.shape, " ")) -- 1 3
print(table.concat(result.c.shape, " ")) -- 1 3
```

:::warning[Gotchas]

- Input must be 3-D `{B, T, E}`. There is no `batch_first` option.
- Pass the previous state as `{ h = h, c = c }` to continue a sequence. Both tensors need shape `{B, H}`.
- When you omit the state, the layer starts with zeros. It does not keep state between calls.
- There is no `num_layers` or `bidirectional` option on this class.

:::

### RNNCell

**Use case:** Run one RNN step at a time, for example when you control the loop or feed the output back as the next input.

`RNNCell` reads one input step with shape `{input_size}` or `{batch, input_size}`. It returns a tensor with shape `{hidden_size}` or `{batch, hidden_size}`. You can pass the previous hidden state `hx` with the same shape as the output.

```text
Modules.RNNCell.new(input_size, hidden_size, bias?, nonlinearity?) -> RNNCell
cell(input, hx?) -> Tensor
```

```lua
local cell = Modules.RNNCell.new(2, 3)
local x = LewaTorch.tensor({ 1, 2 }) -- shape 2
local h = cell(x)
print(table.concat(h.shape, " ")) -- 3
```

:::note[Notes]

- `bias` defaults to `true` and `nonlinearity` defaults to `"tanh"`.
- A 1-D input returns a 1-D output. A 2-D input returns a 2-D output.
- When you omit `hx`, the hidden state starts at zero.

:::

### GRUCell

**Use case:** Run one GRU step at a time.

`GRUCell` reads one input step with shape `{input_size}` or `{batch, input_size}`. It returns a tensor with shape `{hidden_size}` or `{batch, hidden_size}`. `hx` is optional.

```text
Modules.GRUCell.new(input_size, hidden_size, bias?) -> GRUCell
cell(input, hx?) -> Tensor
```

```lua
local cell = Modules.GRUCell.new(2, 3)
local x = LewaTorch.tensor({ 1, 2 }) -- shape 2
local h = cell(x)
print(table.concat(h.shape, " ")) -- 3
```

:::note[Notes]

- `bias` defaults to `true`.
- A 1-D input returns a 1-D output.
- When you omit `hx`, the hidden state starts at zero.

:::

### LSTMCell

**Use case:** Run one LSTM step at a time, carrying both the short and long memory by hand.

`LSTMCell` reads one input step with shape `{input_size}` or `{batch, input_size}` and an optional state. The state can be `{ h = ..., c = ... }` or `{ h, c }`. The result is a table `{ h = ..., c = ... }` with the same rank as the input.

```text
Modules.LSTMCell.new(input_size, hidden_size, bias?) -> LSTMCell
cell(input, state?) -> { h: Tensor, c: Tensor }
```

```lua
local cell = Modules.LSTMCell.new(2, 3)
local x = LewaTorch.tensor({ 1, 2 }) -- shape 2
local state = cell(x)
print(table.concat(state.h.shape, " ")) -- 3
print(table.concat(state.c.shape, " ")) -- 3
```

:::warning[Gotcha]

- The layer does not store the state between calls. Pass it back in yourself.

:::

:::note[Notes]

- `bias` defaults to `true`.
- A 1-D input gives 1-D `h` and `c`. A 2-D input gives 2-D `h` and `c`.

:::

## Attention and transformer layers

### MultiheadAttention

**Use case:** Let each step in a sequence look at every other step, in several independent ways ("heads") at once.

`MultiheadAttention` reads a 3-D input `{batch, time, embed_dim}` and returns `{batch, time, embed_dim}`. It holds child `Linear` modules `q_proj`, `k_proj`, `v_proj`, and `out_proj`. `embed_dim` must divide evenly by `num_heads`. With `causal = true`, each position can see only keys up to its own position. With a cache, the layer reads the earlier keys and values from the cache and appends the new ones.

```text
Modules.MultiheadAttention.new(embed_dim, num_heads, causal?, useBias?, rng?) -> MultiheadAttention
attn(input, cache?) -> Tensor
```

```lua
local attn = Modules.MultiheadAttention.new(4, 2)
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } } }) -- shape 1 2 4
local out = attn(x)
print(table.concat(out.shape, " ")) -- 1 2 4
```

:::warning[Gotchas]

- The cache table is changed in place: the layer writes new keys and values and advances `cache.len`.
- A full cache raises `MultiheadAttention cache overflow`. Make `maxLen` large enough for all steps.
- Do not reuse a cache for a different sequence. Make a new table or set `len` back to `0`.

:::

:::note[Notes]

- A cache is a table `{ len, maxLen, k, v }`. `len` starts at `0`. `k` and `v` have shape `{batch * num_heads, maxLen, head_dim}`.
- `head_dim` is `embed_dim / num_heads`. You can read it on the layer.

:::

### CrossAttention

**Use case:** Let one sequence (the query) look at another sequence (the memory), for example a decoder looking at an encoder output.

`CrossAttention` reads `query` and `memory`, both 3-D with the last dimension `embed_dim`. The result has the query's batch and time sizes and the last dimension `embed_dim`. It holds `q_proj`, `k_proj`, `v_proj`, and `out_proj` child modules.

```text
Modules.CrossAttention.new(embed_dim, num_heads) -> CrossAttention
attn(query, memory) -> Tensor
```

```lua
local attn = Modules.CrossAttention.new(4, 2)
local query = LewaTorch.tensor({ { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } } }) -- shape 1 2 4
local memory = LewaTorch.tensor({ { { 9, 10, 11, 12 } } }) -- shape 1 1 4
local out = attn(query, memory)
print(table.concat(out.shape, " ")) -- 1 2 4
```

:::warning[Gotchas]

- `embed_dim` must divide evenly by `num_heads`.
- Both inputs must be 3-D and have the same last size.
- This class has no `causal` or `useBias` option.

:::

### TransformerEncoderLayer

**Use case:** One block that applies self-attention and a small feed-forward network, each with a residual add.

`TransformerEncoderLayer` reads `{batch, time, d_model}` and returns the same shape. It uses pre-normalization: it normalizes the input, runs attention, adds the result to the input, then normalizes again and runs the feed-forward layers. `self_attn` is a non-causal `MultiheadAttention`. Fields: `self_attn`, `linear1`, `linear2`, `norm1`, `norm2`, `dropout1`, `dropout2`, `activation`.

```text
Modules.TransformerEncoderLayer.new(d_model, nhead, dim_feedforward?, dropout?, activation?) -> TransformerEncoderLayer
layer(input) -> Tensor
```

```lua
local layer = Modules.TransformerEncoderLayer.new(4, 2, 8)
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } } }) -- shape 1 2 4
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 2 4
```

:::tip[Tip]

- `dim_feedforward` defaults to `2048`. Pass a smaller value for small models.

:::

:::warning[Gotchas]

- `dropout` defaults to `0`. The value must be in `[0, 1)`.
- `d_model` must divide evenly by `nhead`.

:::

:::note[Note]

- `activation` is `"gelu"` (default) or `"relu"`.

:::

### TransformerDecoderLayer

**Use case:** One decoder block: self-attention, cross-attention on encoder memory, then a feed-forward network.

`TransformerDecoderLayer` reads a target tensor `tgt` with shape `{batch, time, d_model}` and an optional memory tensor with the same shape rules. When you omit `memory`, the layer uses `tgt` as its own memory. It returns `{batch, time, d_model}`. Fields: `self_attn` (non-causal), `multihead_attn`, `linear1`, `linear2`, `norm1`, `norm2`, `norm3`, `dropout1`, `dropout2`, `dropout3`, `activation`.

```text
Modules.TransformerDecoderLayer.new(d_model, nhead, dim_feedforward?, dropout?, activation?) -> TransformerDecoderLayer
layer(tgt, memory?) -> Tensor
```

```lua
local layer = Modules.TransformerDecoderLayer.new(4, 2, 8)
local tgt = LewaTorch.tensor({ { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } } }) -- shape 1 2 4
local memory = LewaTorch.tensor({ { { 9, 10, 11, 12 } } }) -- shape 1 1 4
local out = layer(tgt, memory)
print(table.concat(out.shape, " ")) -- 1 2 4
```

:::warning[Gotchas]

- `self_attn` is not causal, unlike the attention in [GPTBlock](#gptblock).
- `memory` must be 3-D with the last size `d_model`. The time size can differ from `tgt`.

:::

:::note[Note]

- `activation` is `"gelu"` (default) or `"relu"`.

:::

### TransformerEncoder

**Use case:** Stack several copies of an encoder layer into one module.

`TransformerEncoder` takes one prepared encoder layer, copies it `num_layers - 1` times, and runs the stack in order. The passed layer is the first layer. You can add a final `norm` module. The forward pass reads `{batch, time, d_model}` and returns the same shape.

```text
Modules.TransformerEncoder.new(encoder_layer, num_layers, norm?) -> TransformerEncoder
encoder(input) -> Tensor
```

```lua
local layer = Modules.TransformerEncoderLayer.new(4, 2, 8)
local encoder = Modules.TransformerEncoder.new(layer, 2)
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } } }) -- shape 1 2 4
local out = encoder(x)
print(table.concat(out.shape, " ")) -- 1 2 4
```

:::warning[Gotcha]

- `num_layers` must be a positive whole number.

:::

:::note[Notes]

- Copies are deep copies with their own parameters. Training one layer does not change the others.
- The stack is stored in the `layers` field.

:::

### TransformerDecoder

**Use case:** Stack several copies of a decoder layer into one module.

`TransformerDecoder` takes one prepared decoder layer, copies it `num_layers - 1` times, and runs the stack in order. You can add a final `norm` module. The forward pass takes `tgt` and an optional `memory` and returns `{batch, time, d_model}`.

```text
Modules.TransformerDecoder.new(decoder_layer, num_layers, norm?) -> TransformerDecoder
decoder(tgt, memory?) -> Tensor
```

```lua
local layer = Modules.TransformerDecoderLayer.new(4, 2, 8)
local decoder = Modules.TransformerDecoder.new(layer, 2)
local tgt = LewaTorch.tensor({ { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } } }) -- shape 1 2 4
local out = decoder(tgt)
print(table.concat(out.shape, " ")) -- 1 2 4
```

:::warning[Gotcha]

- `num_layers` must be a positive whole number.

:::

:::note[Notes]

- Copies are deep copies with their own parameters.
- When you omit `memory`, every layer uses `tgt` as its own memory.

:::

### GPTBlock

**Use case:** One pre-normalization causal block for a language model that predicts the next token. Each position can see earlier positions but not later ones.

`GPTBlock` reads `{batch, time, d_model}` and an optional KV cache. It returns `{batch, time, d_model}`. The self-attention is causal. The feed-forward network uses GELU. `norm` is `"layer"` (default) for `LayerNorm` or `"rms"` for `RMSNorm`.

```text
Modules.GPTBlock.new(d_model, nhead, dim_feedforward?, dropout?, norm?, rng?) -> GPTBlock
block(input, cache?) -> Tensor
```

```lua
local block = Modules.GPTBlock.new(4, 2, 8, 0.0, "rms")
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } } }) -- shape 1 2 4
local out = block(x)
print(table.concat(out.shape, " ")) -- 1 2 4
```

:::warning[Gotchas]

- `norm` must be `"layer"` or `"rms"`.
- The activation is always GELU. There is no activation option.

:::

:::note[Notes]

- `cache` is the same `{ len, maxLen, k, v }` table that [MultiheadAttention](#multiheadattention) uses.
- `dim_feedforward` defaults to `2048`.

:::

## Lazy layers

### LazyLinear

**Use case:** Build a linear layer when you do not know the input feature count until the first forward pass.

`LazyLinear` takes `out_features`. On the first forward pass it reads the size of the last input dimension, creates `weight` with shape `{out_features, in_features}`, and creates `bias` when you asked for it. After that first call, `in_features` is set and `has_uninitialized_params()` returns `false`.

```text
Modules.LazyLinear.new(out_features, bias?) -> LazyLinear
layer(input) -> Tensor
layer:has_uninitialized_params() -> boolean
```

```lua
local layer = Modules.LazyLinear.new(3)
local x = LewaTorch.tensor({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } }) -- shape 2 4
print(layer:has_uninitialized_params()) -- true
local out = layer(x)
print(table.concat(out.shape, " ")) -- 2 3
print(layer:has_uninitialized_params()) -- false
```

:::warning[Gotchas]

- The weight is created only on the first call. Call the layer once before you save a checkpoint or build an optimizer.
- The first call fixes `in_features`. A later input with a different last size raises an error.

:::

:::note[Note]

- `bias` defaults to `true`.

:::

### LazyConv1d

**Use case:** Build a 1-D convolution layer when you do not know the input channel count until the first forward pass.

`LazyConv1d` takes `out_channels` and the usual convolution settings. On the first forward pass it reads the input channel count from dimension 2, creates `weight` with shape `{out_channels, in_channels / groups, K}`, and creates `bias` when asked. The forward pass reads `{N, C, L}` and returns `{N, out_channels, L_out}`.

```text
Modules.LazyConv1d.new(out_channels, kernel_size, stride?, padding?, dilation?, groups?, bias?) -> LazyConv1d
layer(input) -> Tensor
layer:has_uninitialized_params() -> boolean
```

```lua
local layer = Modules.LazyConv1d.new(2, 2)
local x = LewaTorch.tensor({ { { 1, 2, 3 } } }) -- shape 1 1 3
print(layer:has_uninitialized_params()) -- true
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 2 2
print(layer:has_uninitialized_params()) -- false
```

:::warning[Gotchas]

- The input must be 3-D. The channel count must divide by `groups`.
- Only `groups = 1` works with the current kernels.
- The weight is fixed after the first call. A later input with a different channel count raises an error.

:::

### LazyConv2d

**Use case:** Build a 2-D convolution layer when the input channel count will be known only when data arrives.

`LazyConv2d` reads `{N, C, H, W}` and returns `{N, out_channels, H_out, W_out}`. On the first forward pass it reads the input channel count from dimension 2 and creates `weight` with shape `{out_channels, in_channels / groups, KH, KW}`.

```text
Modules.LazyConv2d.new(out_channels, kernel_size, stride?, padding?, dilation?, groups?, bias?) -> LazyConv2d
layer(input) -> Tensor
layer:has_uninitialized_params() -> boolean
```

```lua
local layer = Modules.LazyConv2d.new(2, 2)
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 2 1 1
```

:::warning[Gotchas]

- The input must be 4-D. The channel count must divide by `groups`.
- The weight is created on first use. Save checkpoints and build optimizers after that first call.

:::

:::note[Note]

- `bias` defaults to `true`. `groups` default is `1`.

:::

### LazyConv3d

**Use case:** Build a 3-D convolution layer when the input channel count is unknown at construction time.

`LazyConv3d` reads `{N, C, D, H, W}` and returns `{N, out_channels, D_out, H_out, W_out}`. On the first forward pass it reads the input channel count from dimension 2 and creates `weight` with shape `{out_channels, in_channels / groups, KD, KH, KW}`.

```text
Modules.LazyConv3d.new(out_channels, kernel_size, stride?, padding?, dilation?, groups?, bias?) -> LazyConv3d
layer(input) -> Tensor
layer:has_uninitialized_params() -> boolean
```

```lua
local layer = Modules.LazyConv3d.new(2, 2)
local x = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } } } }) -- shape 1 1 2 2 2
local out = layer(x)
print(table.concat(out.shape, " ")) -- 1 2 1 1 1
```

:::warning[Gotcha]

- The input must be 5-D. The channel count must divide by `groups`.

:::

:::note[Notes]

- `bias` defaults to `true`. `groups` default is `1`.
- The weight is created on first use.

:::

## Combine the methods

After you know each layer on its own, use these recipes to see how layers fit together. These examples mix classes from this page with base layers from [Core layers](./modules-layers.md).

### Recipe: an image block

```lua
local block = {
    conv = Modules.Conv2d.new(1, 4, 3, 1, 1),
    relu = Modules.ReLU.new(),
    pool = Modules.MaxPool2d.new(2, 2),
    flatten = Modules.Flatten.new(2),
}
local x = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local y = block.conv(x)
y = block.relu(y)
y = block.pool(y)
print(table.concat(y.shape, " ")) -- 1 4 1 1
y = block.flatten(y)
print(table.concat(y.shape, " ")) -- 1 4
```

### Recipe: read a sequence and take the last step

```lua
local rnn = Modules.RNN.new(2, 3)
local x = LewaTorch.tensor({ { { 1, 2 }, { 3, 4 }, { 5, 6 } } }) -- shape 1 3 2
local output, hN = rnn(x)
local last = output:narrow(2, 3, 1):squeeze(2)
print(table.concat(last.shape, " ")) -- 1 3
print(table.concat(hN.shape, " ")) -- 1 1 3
```

### Recipe: feed a sequence through an LSTM cell one step at a time

```lua
local cell = Modules.LSTMCell.new(2, 3)
local x = LewaTorch.tensor({ { { 1, 2 }, { 3, 4 }, { 5, 6 } } }) -- shape 1 3 2
local state = nil
for t = 1, 3 do
    local step = x:narrow(2, t, 1):squeeze(2)
    state = cell(step, state)
end
print(table.concat(state.h.shape, " ")) -- 1 3
print(table.concat(state.c.shape, " ")) -- 1 3
```

### Recipe: stack two encoder layers

```lua
local layer = Modules.TransformerEncoderLayer.new(4, 2, 8)
local encoder = Modules.TransformerEncoder.new(layer, 2)
local x = LewaTorch.tensor({ { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } } }) -- shape 1 2 4
local out = encoder(x)
print(table.concat(out.shape, " ")) -- 1 2 4
```

### Recipe: reuse a key/value cache across two steps

```lua
local attn = Modules.MultiheadAttention.new(4, 2, true)
local cache = {
    len = 0,
    maxLen = 4,
    k = LewaTorch.zeros({ 2, 4, 2 }),
    v = LewaTorch.zeros({ 2, 4, 2 }),
}
local step1 = LewaTorch.tensor({ { { 1, 2, 3, 4 } } }) -- shape 1 1 4
local step2 = LewaTorch.tensor({ { { 5, 6, 7, 8 } } }) -- shape 1 1 4
local out1 = attn(step1, cache)
local out2 = attn(step2, cache)
print(table.concat(out1.shape, " ")) -- 1 1 4
print(table.concat(out2.shape, " ")) -- 1 1 4
print(cache.len) -- 2
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Conv2d needs 4D [N,C,H,W] input` | The input has the wrong number of dimensions. | Pass a 4-D tensor, or use the module for the right rank. |
| `conv2d only supports groups=1 for now` | You passed `groups` other than `1`. | Keep `groups = 1`. |
| `MaxPool1d: return_indices=true is not supported` | Max pool layers do not return indices. | Use `FractionalMaxPool2d` with `return_indices = true`, or build indices yourself. |
| `max_pool2d dilation not supported` or `max_pool2d ceilMode not supported` | The pool function behind the layer rejects those options. | Keep `dilation = 1` and `ceil_mode = false`. |
| `UpsamplingNearest2d: size must be specified` | The constructor got no size. | Pass a table such as `{ 4, 4 }`. |
| `MultiheadAttention embed_dim must split evenly across num_heads` | `embed_dim` is not a multiple of `num_heads`. | Pick sizes that divide evenly. |
| `MultiheadAttention cache overflow` | The cache is full. | Use a larger `maxLen` or start a new cache. |
| `LSTM needs 3D [B,T,E] input` | The input is not 3-D, or it uses time first. | Pass `{B, T, E}`. |
| Non-constant padding fails on a gradient tensor | Reflection, replication, and circular padding have no backward pass. | Detach the input or pad it outside the graph. |
| A lazy layer has no `weight` before its first call | Lazy layers build parameters on the first forward pass. | Call the layer once before saving or building an optimizer. |

## Next steps

- [Modules](./modules.md): the base `Module` class, containers, hooks, and state dicts.
- [Core layers](./modules-layers.md): `Linear`, `Embedding`, activations, dropout, and normalization layers.
- [Activations](./nn-activations.md): the stateless functions behind the activation layers.
- [Convolution and pooling functions](./nn-functional-conv-pool.md): the stateless versions of these layers.
- [Vision helpers](./nn-functional-vision.md): resizing, grids, and patches.
- [Optimizers](./optimizers.md): update layer parameters from gradients.
- [Reference](./reference.md): the full module class list.
