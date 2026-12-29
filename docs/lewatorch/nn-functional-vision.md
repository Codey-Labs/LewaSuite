---
description: "Resize images, sample grids, reshuffle pixels, and fold or unfold patches with LewaTorch vision and resampling functions."
---

# Vision and Resampling Functions

This page covers the functions that change the size or the layout of an image tensor. The functions are in two tables: `LewaTorch.NN.Functional` and `LewaTorch.NN.Image`. Each function has its own section with a use case, an example, and tips.

Read [Neural Network Functions](./nn.md) first for a plain-language overview, and [Tensors](./tensors.md) for what a shape and a dtype are.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Know your shapes first

An **image tensor** stores pictures as numbers. Its shape has four entries, written `[N, C, H, W]`:

- `N` is the number of pictures in the group. This group is called a **batch**.
- `C` is the number of **channels**. One channel is a black-and-white picture. Three channels are a red, green, and blue picture.
- `H` is the number of rows (height).
- `W` is the number of columns (width).

A 3-D tensor has shape `[N, C, L]`. Think of it as a batch of one-dimensional signals of length `L`. A 5-D tensor has shape `[N, C, D, H, W]`. Think of it as a batch of small blocks (volumes).

**Resizing** changes `H` and `W` (and `D` for volumes). It never changes `N` or `C`. To invent values between the old numbers, the function uses a rule called an **interpolation mode**. This page explains each mode in plain words.

The examples use a tiny 2 by 2 image so that you can check every number:

```lua
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
print(table.concat(image.shape, " ")) -- 1 1 2 2
```

A tensor can also carry **gradients** when `requires_grad = true`. One function on this page supports gradients (`NN.Image.interpolate`). The functions in `NN.Functional` do not. Each section says which rule applies.

## Which function should I use?

| Goal | Function | Notes |
| --- | --- | --- |
| Resize a 3-D, 4-D, or 5-D tensor with one call | [`interpolate`](#interpolate) in `NN.Functional` | Accepts `size` or `scale_factor`. No gradient tracking. |
| Resize a 4-D image and keep gradients | [`NN.Image.interpolate`](#nnimageinterpolate) | Uses `{H, W}` size only. Modes: `nearest`, `bilinear`, `area`, `bicubic`. |
| Resize with a fixed mode | [`upsample_nearest1d`](#upsample_nearest1d), [`upsample_nearest2d`](#upsample_nearest2d), [`upsample_nearest3d`](#upsample_nearest3d), [`upsample_linear1d`](#upsample_linear1d), [`upsample_bilinear2d`](#upsample_bilinear2d), [`upsample_trilinear3d`](#upsample_trilinear3d) | Shortcuts around `NN.Functional.interpolate`. |
| Read values at chosen positions | [`grid_sample`](#grid_sample) | Uses a grid of x and y positions in the range `-1` to `1`. |
| Build such a grid from a small matrix | [`affine_grid`](#affine_grid) | Each matrix is 2 rows by 3 columns. |
| Move channels into pixels, or pixels into channels | [`pixel_shuffle`](#pixel_shuffle), [`pixel_unshuffle`](#pixel_unshuffle) | Both need a 4-D input. |
| Cut an image into sliding patches, or add patches back | [`unfold`](#unfold), [`fold`](#fold) | `unfold` returns `[N, C * kernelH * kernelW, L]`. |
| Pick a downsample mode by size | [`NN.Image.recommendedMode`](#nnimagerecommendedmode) | Returns `"area"` or `"nearest"`. |

Do not confuse the two `interpolate` functions. They have different argument lists and different modes. The function in `NN.Functional` accepts 3-D, 4-D, and 5-D tensors and returns a fresh tensor with no gradient history. `NN.Image.interpolate` accepts only a 4-D tensor, takes a `{H, W}` size, adds the mode `"area"`, and records backward steps when the input needs gradients.

## Resize with NN.Functional

Every function in this section is a field of `LewaTorch.NN.Functional`. `NN.Functional` holds stateless operations: the same input gives the same output, and no values are stored between calls.

### interpolate(...)

**Use case:** Change the height and width (or depth, height, and width) of a tensor to a new size. Use this when you need one function for 3-D, 4-D, and 5-D inputs, or when you want to give a scale factor instead of a size.

The function reads the last dimensions (the **spatial dimensions**) and rewrites them. A 3-D input has one spatial dimension, a 4-D input has two, and a 5-D input has three. Give either `size` or `scale_factor`:

- `size` is a number or a table with one entry per spatial dimension. Each entry must be a whole number of at least `1`. A number is accepted only when there is one spatial dimension.
- `scale_factor` is a number or a table with one entry per spatial dimension. Each entry must be greater than `0`. The new size is `floor(old * scale)`, never less than `1`.
- `mode` picks the value rule. The default is `"nearest"`. `"linear"` needs a 3-D input, `"bilinear"` and `"bicubic"` need a 4-D input, and `"trilinear"` needs a 5-D input.
- `align_corners` changes where the corners of the output map to. It defaults to `false`. It has no effect on `"nearest"`.
- `recompute_scale_factor` is accepted and does nothing. `antialias = true` raises an error because the library does not implement it.

With `align_corners = false`, a linear or cubic mode maps an output position to `(position + 0.5) * oldSize / newSize - 0.5`. With `align_corners = true`, it maps the corner to the corner with `position * (oldSize - 1) / (newSize - 1)`. `"nearest"` picks `floor(position * oldSize / newSize)`.

```text
NN.Functional.interpolate(
    input: Tensor,
    size: number | {number}?,
    scale_factor: number | {number}?,
    mode: string?,
    align_corners: boolean?,
    recompute_scale_factor: boolean?,
    antialias: boolean?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local up = F.interpolate(image, { 4, 4 }, nil, "nearest")
print(table.concat(up.shape, " ")) -- 1 1 4 4
print(table.concat(up:to_table(), " ")) -- 1 1 2 2 1 1 2 2 3 3 4 4 3 3 4 4
```

:::tip[Tip]

- To use `scale_factor`, pass `nil` in the `size` slot: `F.interpolate(image, nil, 2)` gives a 4 by 4 output from this 2 by 2 image.

:::

:::warning[Gotchas]

- The result is a new tensor built from the input values. It has `requires_grad = false`, even when the input needs gradients. Use [`NN.Image.interpolate`](#nnimageinterpolate) for a 4-D input that needs gradients.
- `mode` must match the number of spatial dimensions. `"bilinear"` on a 3-D input raises `interpolate: mode 'bilinear' expects a 4-D input`.
- A mode name outside `nearest`, `linear`, `bilinear`, `bicubic`, and `trilinear` raises `interpolate: unsupported mode '<name>'`.
- The `"area"` mode belongs to `NN.Image.interpolate`, not this function.

:::

:::note[Note]

- An integer input produces a `Float32` result. A floating input keeps its dtype.

:::

### upsample_nearest1d(...)

**Use case:** Enlarge or shrink a 1-D signal by copying the closest old value. Use this when each old value should fill a block of new positions and you do not want a blend between values.

This is a shortcut for `F.interpolate(input, output_size, nil, "nearest")`. The input must be 3-D `[N, C, L]`. Give `output_size` (a number or a table of one entry) or `scales` (a number or a table of one entry). If `output_size` is not `nil`, the function uses it and ignores `scales`.

```text
NN.Functional.upsample_nearest1d(input: Tensor, output_size: number | {number}?, scales: number | {number}?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local signal = LewaTorch.tensor({ { { 1, 2, 3 } } }) -- shape 1 1 3
local out = F.upsample_nearest1d(signal, 6)
print(table.concat(out.shape, " ")) -- 1 1 6
print(table.concat(out:to_table(), " ")) -- 1 1 2 2 3 3
```

:::warning[Gotchas]

- Both `output_size` and `scales` equal `nil` raises `interpolate: either size or scale_factor must be given`.
- The result has no gradient history.

:::

:::note[Note]

- `nearest` copies values. It does not blend them.

:::

### upsample_nearest2d(...)

**Use case:** Resize a 4-D image by repeating the nearest old value. Use this for fast previews or masks where exact blends do not matter.

This is a shortcut for `F.interpolate(input, output_size, nil, "nearest")`. The input must be 4-D `[N, C, H, W]`. Pass `output_size` as a table `{H_out, W_out}` or pass `scales` as a number or a table of two entries. If `output_size` is not `nil`, `scales` is ignored.

```text
NN.Functional.upsample_nearest2d(input: Tensor, output_size: number | {number}?, scales: number | {number}?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = F.upsample_nearest2d(image, { 2, 3 })
print(table.concat(out.shape, " ")) -- 1 1 2 3
print(table.concat(out:to_table(), " ")) -- 1 1 2 3 3 4
```

:::warning[Gotchas]

- A single number as `output_size` does not work for this 2-D shortcut: it becomes a one-entry table and raises `interpolate: size must have 2 entries`. Pass `{H_out, W_out}`.
- The result has no gradient history.

:::

### upsample_nearest3d(...)

**Use case:** Resize a 5-D volume `[N, C, D, H, W]` by repeating the nearest old value. Use this for small volumetric data such as stacks of image slices.

This is a shortcut for `F.interpolate(input, output_size, nil, "nearest")`. Pass `output_size` as a table `{D_out, H_out, W_out}` or pass `scales` as a number or a table of three entries. If `output_size` is not `nil`, `scales` is ignored.

```text
NN.Functional.upsample_nearest3d(input: Tensor, output_size: number | {number}?, scales: number | {number}?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local volume = LewaTorch.tensor({ { { { { 1, 2 } } } } }) -- shape 1 1 1 1 2
local out = F.upsample_nearest3d(volume, { 1, 1, 4 })
print(table.concat(out.shape, " ")) -- 1 1 1 1 4
print(table.concat(out:to_table(), " ")) -- 1 1 2 2
```

:::warning[Gotchas]

- Pass a table of three entries for `output_size`. A number raises `interpolate: size must have 3 entries`.
- The result has no gradient history.

:::

### upsample_linear1d(...)

**Use case:** Resize a 1-D signal and blend between neighboring values. Use this when the signal should stay smooth instead of showing steps.

This is a shortcut for `F.interpolate(input, output_size, nil, "linear", align_corners)`. The input must be 3-D `[N, C, L]`. The order of the last two arguments matters: `align_corners` is third and `scales` is fourth. With `align_corners = false` (the default), each new value blends the two old values on either side of its position.

```text
NN.Functional.upsample_linear1d(input: Tensor, output_size: number | {number}?, align_corners: boolean?, scales: number | {number}?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local signal = LewaTorch.tensor({ { { 1, 2 } } }) -- shape 1 1 2
local out = F.upsample_linear1d(signal, { 4 })
print(table.concat(out.shape, " ")) -- 1 1 4
print(table.concat(out:to_table(), " ")) -- 1 1.25 1.75 2
```

:::tip[Tip]

- To use `scales`, put `nil` for `output_size` and a boolean for `align_corners`: `F.upsample_linear1d(signal, nil, false, 2)`.

:::

:::warning[Gotcha]

- The result has no gradient history.

:::

:::note[Note]

- `align_corners = true` pins the first and last output values to the first and last input values.

:::

### upsample_bilinear2d(...)

**Use case:** Resize a 4-D image and blend each new pixel from the four nearest old pixels. Use this for smooth photo-like images.

This is a shortcut for `F.interpolate(input, output_size, nil, "bilinear", align_corners)`. The input must be 4-D `[N, C, H, W]`. Pass `output_size` as `{H_out, W_out}` or pass `scales`. `align_corners` is the third argument and `scales` is the fourth.

```text
NN.Functional.upsample_bilinear2d(input: Tensor, output_size: number | {number}?, align_corners: boolean?, scales: number | {number}?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = F.upsample_bilinear2d(image, { 2, 3 })
print(table.concat(out.shape, " ")) -- 1 1 2 3
print(table.concat(out:to_table(), " ")) -- 1 1.5 2 3 3.5 4
```

:::warning[Gotchas]

- A single number in the `output_size` slot raises `interpolate: size must have 2 entries`.
- The result has no gradient history.

:::

:::note[Note]

- `align_corners = true` makes the four corner pixels line up with the four corner input pixels.

:::

### upsample_trilinear3d(...)

**Use case:** Resize a 5-D volume and blend values along depth, height, and width. Use this for smooth volumetric data.

This is a shortcut for `F.interpolate(input, output_size, nil, "trilinear", align_corners)`. The input must be 5-D `[N, C, D, H, W]`. Pass `output_size` as `{D_out, H_out, W_out}` or pass `scales`. `align_corners` is third and `scales` is fourth.

```text
NN.Functional.upsample_trilinear3d(input: Tensor, output_size: number | {number}?, align_corners: boolean?, scales: number | {number}?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local volume = LewaTorch.tensor({ { { { { 1, 2 }, { 3, 4 } } } } }) -- shape 1 1 1 2 2
local out = F.upsample_trilinear3d(volume, { 1, 2, 3 })
print(table.concat(out.shape, " ")) -- 1 1 1 2 3
print(table.concat(out:to_table(), " ")) -- 1 1.5 2 3 3.5 4
```

:::warning[Gotchas]

- A single number in the `output_size` slot raises `interpolate: size must have 3 entries`.
- The result has no gradient history.

:::

## Sample with grids

A **grid** is a tensor of positions. `grid_sample` reads the input at those positions. A position has two numbers: `x` (the column direction) and `y` (the row direction), each in the range `-1` to `1`. The value `-1` is the left or top edge and `1` is the right or bottom edge.

### grid_sample(...)

**Use case:** Warp or crop a 4-D image by reading values at chosen positions. Use this together with `affine_grid` for rotation, scaling, and shifts, or alone when you already have a grid.

The input must be 4-D `[N, C, H, W]`. The grid must be 4-D `[N, Hout, Wout, 2]` and its first entry must equal the input batch size `N`. The output has shape `[N, C, Hout, Wout]`. The last entry of the grid holds `{x, y}` in that order.

- `mode` is `"bilinear"` (the default) or `"nearest"`.
- `padding_mode` says what to do for positions outside the image. `"zeros"` (the default) returns `0`. `"border"` copies the nearest edge value. `"reflection"` mirrors the position back inside the image.
- `align_corners` is `false` by default. A grid value `v` maps to pixel index `((v + 1) * size - 1) / 2` when false, and to `(v + 1) * (size - 1) / 2` when true.

```text
NN.Functional.grid_sample(input: Tensor, grid: Tensor, mode: string?, padding_mode: string?, align_corners: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local grid = LewaTorch.tensor({ { { { 0, 0 } } } }) -- one position at the center
local out = F.grid_sample(image, grid)
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(out:item()) -- 2.5
```

:::tip[Tip]

- Put `x` first and `y` second in the last grid entry.

:::

:::warning[Gotchas]

- Only a 4-D input is accepted. Other ranks raise `grid_sample: only 4-D input [N,C,H,W] is supported`.
- A wrong grid shape raises `grid_sample: grid must be [N,Hout,Wout,2]`.
- The result has no gradient history.

:::

:::note[Note]

- With `align_corners = false`, the center `(0, 0)` of a 2 by 2 image sits between all four pixels. The bilinear result is the average, `2.5`.

:::

### affine_grid(...)

**Use case:** Build a grid of positions from a small matrix. Use this to pass a rotation, scale, or shift map into `grid_sample`.

`theta` is a tensor of shape `[N, 2, 3]`. Each 2 by 3 matrix maps an output point `(x, y)` to `x' = t00 * x + t01 * y + t02` and `y' = t10 * x + t11 * y + t12`. `size` must be a table of four entries `{N, C, H, W}`. The batch of `theta` must equal `size[1]`. `C` is required in the table but does not change the result. The output has shape `[N, H, W, 2]`.

With `align_corners = false` (the default), a row position `h` in `0 .. H - 1` maps to `(2 * h + 1 - H) / H`, and a column position `w` maps to `(2 * w + 1 - W) / W`. With `align_corners = true`, the corners map to `-1` and `1`.

```text
NN.Functional.affine_grid(theta: Tensor, size: {number}, align_corners: boolean?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local theta = LewaTorch.tensor({ { { 1, 0, 0 }, { 0, 1, 0 } } }) -- identity matrix, shape 1 2 3
local grid = F.affine_grid(theta, { 1, 1, 2, 2 })
print(table.concat(grid.shape, " ")) -- 1 2 2 2
print(table.concat(grid:to_table(), " ")) -- -0.5 -0.5 0.5 -0.5 -0.5 0.5 0.5 0.5
```

:::warning[Gotchas]

- `theta` must be `[N, 2, 3]`. Another shape raises `affine_grid: theta must be [N,2,3]`.
- `size` must have four entries. A different count raises `affine_grid: size must be {N,C,H,W}`.
- The batch count in `theta` must match `size[1]`. A mismatch raises `affine_grid: theta batch must match size[1]`.
- The result has no gradient history.

:::

:::note[Note]

- With the identity matrix `{ { 1, 0, 0 }, { 0, 1, 0 } }`, the grid keeps the regular layout, so `grid_sample` returns the same values.

:::

## Rearrange and patch helpers

The next functions change the order of values, add slider windows to an image, or rebuild an image from windows. They all return fresh tensors with no gradient history.

### pixel_shuffle(...)

**Use case:** Move groups of channels into the height and width of a 4-D image. Use this when a layer predicts extra channels that should become pixels, so you can enlarge an image without a separate resize step.

`input` must be 4-D `[N, C_in, H, W]`. `upscale_factor` is a positive whole number `r`. `C_in` must be divisible by `r * r`. The output has shape `[N, C_in / (r * r), H * r, W * r]`. Each group of `r * r` channels becomes one `r` by `r` block of pixels.

```text
NN.Functional.pixel_shuffle(input: Tensor, upscale_factor: number) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1 } }, { { 2 } }, { { 3 } }, { { 4 } } } }) -- shape 1 4 1 1
local out = F.pixel_shuffle(x, 2)
print(table.concat(out.shape, " ")) -- 1 1 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotchas]

- Channels that are not divisible by `r * r` raise `pixel_shuffle: channels must be divisible by r^2`.
- The input must be 4-D. Another rank raises `pixel_shuffle: expected 4-D input`.

:::

:::note[Note]

- The module form is `LewaTorch.Modules.PixelShuffle.new(2)`.

:::

### pixel_unshuffle(...)

**Use case:** Do the opposite of `pixel_shuffle`: pack `r` by `r` blocks of each image back into channels. Use this when a later layer should read neighboring pixels as separate channel values.

`input` must be 4-D `[N, C, H, W]`. `downscale_factor` is a positive whole number `r`. Both `H` and `W` must be divisible by `r`. The output has shape `[N, C * r * r, H / r, W / r]`.

```text
NN.Functional.pixel_unshuffle(input: Tensor, downscale_factor: number) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = F.pixel_unshuffle(image, 2)
print(table.concat(out.shape, " ")) -- 1 4 1 1
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotcha]

- A height or width that is not divisible by `r` raises `pixel_unshuffle: spatial sizes must be divisible by r`.

:::

:::note[Notes]

- The module form is `LewaTorch.Modules.PixelUnshuffle.new(2)`.
- Applied after `pixel_shuffle` with the same factor, it restores the original shape and values.

:::

### unfold(...)

**Use case:** Cut a 4-D image into overlapping patches and stack each patch as one row. Use this to turn local neighborhoods into vectors, for example before a simple linear layer.

`input` must be 4-D `[N, C, H, W]`. The other arguments accept a number or a table of two numbers `{for height, for width}`. A table with one entry is copied to both sides. A single number applies to both sides.

- `kernel_size` is the patch size and is required. Each part must be a positive whole number.
- `dilation` is the gap between samples inside a patch. The default is `{ 1, 1 }`.
- `padding` adds zeros around the input. The default is `{ 0, 0 }`.
- `stride` is the step between patch starts. The default is `{ 1, 1 }`.

The output has shape `[N, C * kernelH * kernelW, L]`, where `L = outH * outW` and `outH = floor((H + 2 * paddingH - dilationH * (kernelH - 1) - 1) / strideH) + 1`. `outW` uses the width values in the same way. Values outside the padded input are zero.

```text
NN.Functional.unfold(input: Tensor, kernel_size: number | {number}, dilation: number | {number}?, padding: number | {number}?, stride: number | {number}?) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({
    { { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } } },
}) -- shape 1 1 3 3
local patches = F.unfold(image, 2)
print(table.concat(patches.shape, " ")) -- 1 4 4
print(table.concat(patches:to_table(), " ")) -- 1 2 4 5 2 3 5 6 4 5 7 8 5 6 8 9
```

:::warning[Gotchas]

- The input must be 4-D. Another rank raises `unfold: expected 4-D input [N,C,H,W]`.
- A kernel larger than the padded input gives `unfold: calculated output size is non-positive`.
- The result has no gradient history.

:::

:::note[Note]

- The module form is `LewaTorch.Modules.Unfold.new(2)`.

:::

### fold(...)

**Use case:** Add patch rows back into one image. Use this to turn the rows from `unfold` or from a linear layer back into a 4-D image.

`input` must be 3-D `[N, C * kernelH * kernelW, L]`. `output_size` is `{H_out, W_out}` and `kernel_size` is the patch size; both accept a number or a table of two numbers. `dilation`, `padding`, and `stride` have the same defaults as in `unfold`. The channels must divide by `kernelH * kernelW`, and `L` must equal the number of patch positions computed from `output_size` and the other arguments. Where more than one patch lands on the same output position, `fold` adds the values.

```text
NN.Functional.fold(
    input: Tensor,
    output_size: number | {number},
    kernel_size: number | {number},
    dilation: number | {number}?,
    padding: number | {number}?,
    stride: number | {number}?
) -> Tensor
```

```lua
local F = LewaTorch.NN.Functional
local rows = LewaTorch.tensor({ { { 1, 2, 3, 4 } } }) -- shape 1 1 4
local out = F.fold(rows, { 2, 2 }, 1)
print(table.concat(out.shape, " ")) -- 1 1 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- Use `unfold` with `kernel_size = 1` and `fold` with the same size and output size to copy an image into rows and back.

:::

:::warning[Gotchas]

- The input must be 3-D. Another rank raises `fold: expected 3-D input [N, C*kh*kw, L]`.
- Channels that do not divide by `kernelH * kernelW` raise `fold: channels must be C * kernel_size product`.
- A wrong `L` raises `fold: L does not match output_size, kernel_size, dilation, padding and stride`.

:::

:::note[Note]

- The module form is `LewaTorch.Modules.Fold.new({ 2, 2 }, 1)`.

:::

## Resize with NN.Image

`LewaTorch.NN.Image` holds resampling functions only for 4-D images. Unlike `NN.Functional.interpolate`, these functions keep the gradient connection when the input has `requires_grad = true` and gradients are enabled.

### NN.Image.interpolate(...)

**Use case:** Resize a 4-D image to an exact `{H, W}` size and keep gradients for training. Use this in an image model when the resized image must pass gradients back to the layer before it.

`input` must be 4-D `[N, C, H, W]`. `size` is the pair `{H_out, W_out}`; both values must be whole numbers of at least `1`. `mode` is one of:

- `"nearest"` (the default): copy the nearest source value.
- `"bilinear"`: blend the four nearest source pixels.
- `"area"`: average each source window; good for shrinking.
- `"bicubic"`: blend 16 source pixels with a cubic curve.

`opts` is an optional table with one field, `align_corners` (default `false`). This function does not accept `scale_factor`.

The backward pass is built in for all four modes. For `"nearest"`, `"bilinear"`, and `"area"`, each output gradient goes back to the source pixels that made that output value. For `"bicubic"`, the gradient is spread across the 4 by 4 source taps.

```text
NN.Image.interpolate(input: Tensor, size: {number}, mode: string?, opts: { align_corners: boolean? }?) -> Tensor
```

```lua
local Image = LewaTorch.NN.Image
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
local out = Image.interpolate(image, { 1, 1 }, "area")
print(table.concat(out.shape, " ")) -- 1 1 1 1
print(out:item()) -- 2.5
```

:::tip[Tip]

- `"area"` is the right mode for shrinking. With `{ 1, 1 }` on the 2 by 2 image above, it averages `1, 2, 3, 4` to `2.5`.

:::

:::warning[Gotchas]

- A bad mode raises `interpolate mode must be nearest, bilinear, area or bicubic`.
- A non-4-D input raises `interpolate expects [N, C, H, W]`.
- A bad size raises `interpolate needs size = {H_out, W_out}`.
- This is a different function from [`interpolate`](#interpolate) in `NN.Functional`.

:::

:::note[Notes]

- `align_corners` goes inside an options table: `Image.interpolate(image, { 4, 4 }, "bilinear", { align_corners = true })`.
- The result keeps the input dtype.

:::

### NN.Image.recommendedMode(...)

**Use case:** Pick a resizing mode from the input size and output size. Use this when you shrink images and want the `"area"` mode, without hard-coding the size check.

`input` must be 4-D `[N, C, H, W]`. `size` is `{H_out, W_out}`. The function returns `"area"` when both `H_out < H` and `W_out < W`. In every other case it returns `"nearest"`. It only compares sizes; it does not check the values in the input.

```text
NN.Image.recommendedMode(input: Tensor, size: {number}) -> string
```

```lua
local Image = LewaTorch.NN.Image
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } }) -- shape 1 1 2 2
print(Image.recommendedMode(image, { 1, 1 })) -- area
```

:::warning[Gotchas]

- Use the result with [`NN.Image.interpolate`](#nnimageinterpolate). `NN.Functional.interpolate` does not accept `"area"`.
- A non-4-D input raises `interpolate expects [N, C, H, W]`.
- A bad size raises `interpolate needs size = {H_out, W_out}`.

:::

:::note[Note]

- Growing the image, keeping a size the same, or shrinking only one side returns `"nearest"`.

:::

## Combine the methods

The sections above show each function alone. These recipes mix the functions on purpose. Use them as models after you know each piece.

### Resize up, then shrink back with area averaging

```lua
local F = LewaTorch.NN.Functional
local Image = LewaTorch.NN.Image
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })

local up = F.interpolate(image, { 4, 4 }, nil, "nearest")
local down = Image.interpolate(up, { 2, 2 }, "area")
print(table.concat(up.shape, " ")) -- 1 1 4 4
print(table.concat(down.shape, " ")) -- 1 1 2 2
print(table.concat(down:to_table(), " ")) -- 1 2 3 4
```

### Build a grid, then warp an image

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })
local theta = LewaTorch.tensor({ { { 1, 0, 0 }, { 0, 1, 0 } } })

local grid = F.affine_grid(theta, { 1, 1, 2, 2 })
local warped = F.grid_sample(image, grid)
print(table.concat(grid.shape, " ")) -- 1 2 2 2
print(table.concat(warped.shape, " ")) -- 1 1 2 2
print(table.concat(warped:to_table(), " ")) -- 1 2 3 4
```

### Split pixels into channels and back

```lua
local F = LewaTorch.NN.Functional
local x = LewaTorch.tensor({ { { { 1 } }, { { 2 } }, { { 3 } }, { { 4 } } } })

local shuffled = F.pixel_shuffle(x, 2)
local restored = F.pixel_unshuffle(shuffled, 2)
print(table.concat(shuffled.shape, " ")) -- 1 1 2 2
print(table.concat(restored.shape, " ")) -- 1 4 1 1
print(table.concat(restored:to_table(), " ")) -- 1 2 3 4
```

### Cut an image into 1x1 patches and rebuild it

```lua
local F = LewaTorch.NN.Functional
local image = LewaTorch.tensor({
    { { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } } },
})

local rows = F.unfold(image, 1)
local rebuilt = F.fold(rows, { 3, 3 }, 1)
print(table.concat(rows.shape, " ")) -- 1 1 9
print(table.concat(rebuilt.shape, " ")) -- 1 1 3 3
print(table.concat(rebuilt:to_table(), " ")) -- 1 2 3 4 5 6 7 8 9
```

### Pick a resize mode, then resize

```lua
local Image = LewaTorch.NN.Image
local image = LewaTorch.tensor({ { { { 1, 2 }, { 3, 4 } } } })

local mode = Image.recommendedMode(image, { 1, 1 })
local out = Image.interpolate(image, { 1, 1 }, mode)
print(mode) -- area
print(table.concat(out.shape, " ")) -- 1 1 1 1
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `interpolate: unsupported mode 'area'` | Called `NN.Functional.interpolate` with `"area"`. | Use `NN.Image.interpolate` for `"area"`. |
| `interpolate: mode 'bilinear' expects a 4-D input` | Mode does not match the input rank. | Use `linear` for 3-D, `bilinear` or `bicubic` for 4-D, `trilinear` for 5-D. |
| `interpolate: either size or scale_factor must be given` | Both `size` and `scale_factor` are `nil`. | Pass a `size` or a `scale_factor`. |
| `interpolate: antialias=True is not implemented` | Passed `antialias = true`. | Leave `antialias` as `nil` or `false`. |
| Resized tensor has `requires_grad = false` | Called a function in `NN.Functional`. | Use `NN.Image.interpolate` when you need gradients on a 4-D image. |
| `interpolate: size must have 2 entries` | Passed a number to `upsample_nearest2d` or `upsample_bilinear2d`. | Pass `{H_out, W_out}`. |
| `interpolate: either size or scale_factor must be given` after passing a number third | Put a scale in the `align_corners` slot of `upsample_linear1d`, `upsample_bilinear2d`, or `upsample_trilinear3d`. | Pass `nil` in the size slot, then a boolean for `align_corners`, then the scale. |
| `grid_sample: only 4-D input [N,C,H,W] is supported` | Input is not 4-D. | Use a 4-D input. |
| `grid_sample: grid must be [N,Hout,Wout,2]` | Grid has a wrong shape or rank. | Use shape `[N, Hout, Wout, 2]` with `{x, y}` last. |
| `pixel_shuffle: channels must be divisible by r^2` | Channel count is not a multiple of `r * r`. | Change the channel count or the factor. |
| `pixel_unshuffle: spatial sizes must be divisible by r` | Height or width is not a multiple of `r`. | Change the size or the factor. |
| `fold: L does not match output_size, kernel_size, dilation, padding and stride` | The row count does not fit the output size and kernel settings. | Make `L` equal the computed grid of patch positions. |
| `unfold: calculated output size is non-positive` | Kernel is larger than the padded input. | Use a smaller kernel or add padding. |
| `NN.Image.recommendedMode` returns `"area"` but `NN.Functional.interpolate` rejects it | Mixed the two APIs. | Pass the mode to `NN.Image.interpolate`. |

## Next steps

- [Neural Network Functions](./nn.md): overview of the `NN` tables and conventions.
- [Convolution and pooling](./nn-functional-conv-pool.md): conv layers and pooling functions that also work on 4-D images.
- [Convolution, sequence, and attention modules](./modules-conv-sequence.md): module forms such as `PixelShuffle`, `Unfold`, and `Fold`.
- [Tensors](./tensors.md): shapes, dtypes, and basic fields.
