---
description: "Use LewaTorch.fft and LewaTorch.signal: every Fourier transform, frequency helper, signal window, and STFT/ISTFT function with plain-language beginner explanations, examples, and gotchas."
---

# FFT and Signal

This page documents every function in `LewaTorch.fft` and `LewaTorch.signal`. You do not need to know what a Fourier transform is before you read this page. The primer below explains the ideas in plain words.

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Start here: waves, frequencies, and complex pairs

A signal is a list of numbers over time. For example, the heights of a sound wave at 1000 times in a row.

A Fourier transform takes that list and tells you how much of each repeating rate, or frequency, the list contains. The result is another list of the same size: each entry is an amount of one frequency. The fast way to compute it is called an FFT. LewaTorch computes an exact discrete Fourier transform: it uses a fast method when the length is a power of two, and a direct sum for other lengths.

A complex number is a number with two parts, written `a + b * i`, where `i` is the square root of -1. LewaTorch has no complex number type. It stores a complex value as a pair of tensors instead:

```text
ComplexTensor = { real: Tensor, imag: Tensor }
```

Both parts have the same shape. Call this table a **complex pair**. Most transforms accept either a real tensor (the missing imaginary part is treated as all zeros) or a complex pair. Most transforms also return a complex pair. The inverse real transforms (`irfft`, `irfft2`, `irfftn`) and the Hermitian transforms (`hfft`, `hfft2`, `hfftn`) return a real tensor instead.

Dimensions are 1-based, as everywhere in LewaTorch. When a function has a `dim` argument, `1` is the first dimension and the last dimension is `#shape`.

The `n` and `s` arguments set the number of points in each transform. If the requested length is shorter than the input, values are dropped from the end. If it is longer, the input is padded with zeros. A positive whole number is required.

### What norm means

`norm` controls where the transform divides by the length `N`. `N` is the number of points in the transform: for `fft`, it is the length of the transformed dimension; for `fft2`, `fftn`, and the other multi-dimension transforms, it is the product of the lengths of the transformed dimensions.

| `norm` value | Forward transform | Inverse transform |
| --- | --- | --- |
| `"backward"` (default) | not scaled | divided by `N` |
| `"forward"` | divided by `N` | not scaled |
| `"ortho"` | divided by `sqrt(N)` | divided by `sqrt(N)` |

Any other value raises `fft: norm must be 'backward', 'forward', or 'ortho'`.

### Gradients

When gradient recording is on and an input requires grad, the transforms attach backward work to their result, so you can use them in a training graph. For a complex pair, either part may require grad. The frequency helpers `fftfreq` and `rfftfreq` only build new tensors and do not take part in gradients.

## Start here: windows and frames

A **window** is a list of numbers that rises in the middle and falls at the ends. If you cut a long signal into a short piece and transform the piece, the cut ends look like sudden jumps. Those jumps add energy to frequencies that are not in the signal. To reduce this, you multiply the piece by a window before the transform. The result is cleaner frequency amounts.

Two words appear in the window arguments:

- `periodic` is used by `hann_window`, `hamming_window`, `blackman_window`, `bartlett_window`, and `kaiser_window`. It defaults to `true`. The default divides positions by `window_length` (the periodic form). Pass `periodic = false` to divide by `window_length - 1` (the symmetric form).
- `sym` is used by `cosine_window`, `exponential_window`, `gaussian_window`, `general_cosine_window`, `general_hamming_window`, `lanczos_window`, and `nuttall_window`. It defaults to `true`, which gives a symmetric window. Pass `sym = false` for the periodic form. For `cosine_window`, the symmetric form divides by `window_length` and the periodic form divides by `window_length + 1` when the length is greater than 1.

A **short-time Fourier transform** (STFT) cuts a signal into overlapping frames, multiplies each frame by a window, and transforms each frame. The inverse operation, ISTFT, adds the frames back together into one signal.

## FFT functions

### isComplex(z)

**Use case:** Check whether a value is a complex pair before you pass it to a transform.

`LewaTorch.fft.isComplex` returns `true` when `z` is a table whose `real` and `imag` fields are both tensors. It returns `false` for a plain tensor, a number, a table with missing fields, or a table with non-tensor fields.

```text
fft.isComplex(z) -> boolean
```

```lua
local z = {
    real = LewaTorch.tensor({ 1, 2 }),
    imag = LewaTorch.tensor({ 0, 0 }),
}
print(LewaTorch.fft.isComplex(z)) -- true
```

:::note[Note]

- Pass a plain tensor to get `false`. The function does not change its argument.

:::

### fft(input, n?, dim?, norm?)

**Use case:** Compute the forward Fourier transform of a tensor along one dimension.

`LewaTorch.fft.fft` accepts a real tensor or a complex pair. It transforms along `dim`, which defaults to the last dimension. The output is a complex pair with the same shape, except that the length along `dim` becomes `n` when you pass `n`. The length defaults to the current length of that dimension.

```text
fft.fft(input, n?, dim?, norm?) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({ 1, 0, 0, 0 })
local out = LewaTorch.fft.fft(x)
print(table.concat(out.real.shape, " "))         -- 4
print(table.concat(out.real:to_table(), " "))    -- 1 1 1 1
print(table.concat(out.imag:to_table(), " "))    -- 0 0 0 0
```

:::warning[Gotchas]

- `n` must be a positive whole number. Anything else raises `fft: transform length must be a positive integer`.
- For a complex pair, the `real` and `imag` tensors must have the same shape. A mismatch raises `fft.fft: real and imag shapes differ`.

:::

:::note[Notes]

- `norm` defaults to `"backward"`. See the norm table in the primer.
- The result dtype is `Float64` when the input tensor (or the `real` part of a pair) is `Float64`. Otherwise it is `Float32`.

:::

### ifft(input, n?, dim?, norm?)

**Use case:** Undo a forward transform and return to the original kind of values.

`LewaTorch.fft.ifft` computes the inverse Fourier transform along one dimension. It uses the opposite sign in the complex exponential from `fft`, and under the default `norm = "backward"` it divides the result by the transform length `N`.

```text
fft.ifft(input, n?, dim?, norm?) -> ComplexTensor
```

```lua
local spectrum = {
    real = LewaTorch.tensor({ 1, 0 }),
    imag = LewaTorch.tensor({ 0, 0 }),
}
local out = LewaTorch.fft.ifft(spectrum)
print(table.concat(out.real.shape, " "))         -- 2
print(table.concat(out.real:to_table(), " "))    -- 0.5 0.5
```

:::note[Notes]

- `n` defaults to the length of `dim`. Passing `n` crops or pads the output of the inverse transform.
- The inverse transform accepts a real tensor too. Its imaginary part is treated as zero.
- The same shape and norm rules as `fft` apply.

:::

### fft2(input, s?, dim?, norm?)

**Use case:** Transform a 2-D grid, such as an image or a matrix, along two dimensions.

`LewaTorch.fft.fft2` applies the forward transform along two dimensions. By default these are the last two dimensions, `{#shape - 1, #shape}`. Pass `dim` as one dimension number or as a table of dimension numbers to choose other dimensions. Pass `s` as a table with one target length per transformed dimension when you want to crop or zero-pad.

```text
fft.fft2(input, s?, dim?, norm?) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({ { 1, 0 }, { 0, 0 } })
local out = LewaTorch.fft.fft2(x)
print(table.concat(out.real.shape, " "))        -- 2 2
print(table.concat(out.real:to_table(), " "))   -- 1 1 1 1
```

:::warning[Gotchas]

- The input must have at least two dimensions. For a 1-D tensor, pass `dim` explicitly or use `fft`.
- `s` must be a table for a two-dimension transform. A plain number raises `fft.fft2: sizes must be a table for multi-dim transforms` when you also pass two dimensions.

:::

:::note[Note]

- `dim` and `s` are independent: `dim` picks where to work, `s` picks the output length along those dimensions.

:::

### ifft2(input, s?, dim?, norm?)

**Use case:** Undo `fft2` and return a 2-D grid of real or complex values.

`LewaTorch.fft.ifft2` applies the inverse transform along two dimensions. The default dimensions are the last two. Under the default norm, each dimension is divided by its transform length.

```text
fft.ifft2(input, s?, dim?, norm?) -> ComplexTensor
```

```lua
local spectrum = {
    real = LewaTorch.tensor({ { 1, 1 }, { 1, 1 } }),
    imag = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } }),
}
local out = LewaTorch.fft.ifft2(spectrum)
print(table.concat(out.real:to_table(), " "))   -- 1 0 0 0
```

:::warning[Gotcha]

- Like `fft2`, the input needs at least two dimensions, and `s` must be a table when you pass two dimensions.

:::

:::note[Note]

- The example is the inverse of a constant spectrum: all the signal ends up in the first position.

:::

### fftn(input, s?, dims?, norm?)

**Use case:** Transform a tensor with three or more dimensions, or any set of dimensions you choose.

`LewaTorch.fft.fftn` applies the forward transform along every dimension in `dims`. When `dims` is omitted, it transforms every dimension from `1` to `ndim`. `dims` can be one number or a table of numbers. `s` can be a table of target lengths (one per transformed dimension), or a single number when `dims` lists only one dimension.

```text
fft.fftn(input, s?, dims?, norm?) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({ { { 1, 0 } } })
local out = LewaTorch.fft.fftn(x)
print(table.concat(out.real.shape, " "))        -- 1 1 2
print(table.concat(out.real:to_table(), " "))   -- 1 1
```

:::warning[Gotcha]

- A plain number for `s` raises `fft.fftn: sizes must be a table for multi-dim transforms` unless `dims` selects only one dimension.

:::

:::note[Notes]

- Dimensions with size `1` do nothing to the values.
- `fft2` is the two-dimension shortcut; `fftn` is the general form.

:::

### ifftn(input, s?, dims?, norm?)

**Use case:** Undo `fftn` over one or more dimensions.

`LewaTorch.fft.ifftn` is the inverse of `fftn`. It accepts a real tensor or a complex pair. With no `dims`, it works over every dimension. The default `norm` divides by the product of the transformed lengths.

```text
fft.ifftn(input, s?, dims?, norm?) -> ComplexTensor
```

```lua
local spectrum = {
    real = LewaTorch.tensor({ { { 1, 0 } } }),
    imag = LewaTorch.tensor({ { { 0, 0 } } }),
}
local out = LewaTorch.fft.ifftn(spectrum)
print(table.concat(out.real.shape, " "))        -- 1 1 2
print(table.concat(out.real:to_table(), " "))   -- 0.5 0.5
```

:::tip[Tip]

- Pass the same `norm` to `fftn` and `ifftn` when you want a clean round trip.

:::

:::note[Note]

- `s` and `dims` follow the same table rules as in `fftn`.

:::

### rfft(input, n?, dim?, norm?, onesided?)

**Use case:** Transform a real tensor and keep only the non-redundant half of the spectrum.

`LewaTorch.fft.rfft` computes the transform of a real tensor. The imaginary axis is known to be zero, so the result only needs about half of the frequency bins. By default the output length along `dim` is `n // 2 + 1`. The output is a complex pair.

```text
fft.rfft(input, n?, dim?, norm?, onesided?) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({ 1, 0, 0, 0 })
local out = LewaTorch.fft.rfft(x)
print(table.concat(out.real.shape, " "))        -- 3
print(table.concat(out.real:to_table(), " "))   -- 1 1 1
```

:::tip[Tips]

- Pass `onesided = false` to keep all `n` frequency bins instead of `n // 2 + 1`.
- Use `irfft` to turn the half spectrum back into a real signal.

:::

:::warning[Gotcha]

- The input must be a real tensor. A complex pair raises `fft.rfft: input must be a real Tensor`.

:::

:::note[Note]

- `n` defaults to the length of `dim`. A different `n` crops or zero-pads before the transform.

:::

### irfft(input, n?, dim?, norm?)

**Use case:** Rebuild a real signal from a half spectrum made by `rfft`.

`LewaTorch.fft.irfft` expands the half spectrum using the mirror rule of real signals, then runs the inverse transform. It returns a real tensor. When `n` is omitted, the output length along `dim` is `(m - 1) * 2`, where `m` is the input length along `dim`.

```text
fft.irfft(input, n?, dim?, norm?) -> Tensor
```

```lua
local spectrum = {
    real = LewaTorch.tensor({ 1, 1, 1 }),
    imag = LewaTorch.tensor({ 0, 0, 0 }),
}
local out = LewaTorch.fft.irfft(spectrum)
local values = out:to_table()
print(table.concat(out.shape, " "))             -- 4
print(string.format("%.1f", values[1]))         -- 1.0
```

:::warning[Gotcha]

- `n` must be at least `2 * (m - 1)`, where `m` is the input length along `dim`. A smaller value raises `fft.irfft: n is too small for the half spectrum`.

:::

:::note[Notes]

- A real tensor is accepted as input too. Its imaginary part is treated as zero.
- The result dtype is `Float64` when the input `real` part is `Float64`. Otherwise it is `Float32`.

:::

### rfft2(input, s?, dim?, norm?)

**Use case:** Transform a real 2-D grid, such as a single-channel image, and keep the half spectrum.

`LewaTorch.fft.rfft2` is the real-input two-dimension transform. By default it works on the last two dimensions and keeps `n // 2 + 1` frequency bins along the last transformed dimension.

```text
fft.rfft2(input, s?, dim?, norm?) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({ { 1, 0, 0 }, { 0, 0, 0 } })
local out = LewaTorch.fft.rfft2(x)
print(table.concat(out.real.shape, " "))        -- 2 2
print(table.concat(out.real:to_table(), " "))   -- 1 1 1 1
```

:::warning[Gotchas]

- The input must be a real tensor. A complex pair raises `fft.rfftn: input must be a real Tensor` (the check is inside `rfftn`).
- The input needs at least two dimensions, because the default dimensions are the last two.

:::

:::note[Note]

- `s` is a table of target lengths, as in `fft2`.

:::

### irfft2(input, s?, dim?, norm?)

**Use case:** Rebuild a real 2-D grid from an `rfft2` half spectrum.

`LewaTorch.fft.irfft2` is the inverse of `rfft2`. With default dimensions it mirrors the half spectrum along the last dimension and returns a real tensor.

```text
fft.irfft2(input, s?, dim?, norm?) -> Tensor
```

```lua
local spectrum = {
    real = LewaTorch.tensor({ { 1, 1 }, { 1, 1 } }),
    imag = LewaTorch.tensor({ { 0, 0 }, { 0, 0 } }),
}
local out = LewaTorch.fft.irfft2(spectrum)
print(table.concat(out.shape, " "))             -- 2 2
print(table.concat(out:to_table(), " "))        -- 1 0 0 0
```

:::tip[Tip]

- The default output length on the last transformed dimension is `(size - 1) * 2`. Pass `s` to change it.

:::

:::note[Note]

- A real tensor input is treated as a complex pair with zero imaginary part.

:::

### rfftn(input, s?, dims?, norm?)

**Use case:** Transform a real tensor with three or more dimensions, or any set of dimensions, and keep the half spectrum.

`LewaTorch.fft.rfftn` applies the forward transform to every dimension in `dims` (default: all dimensions). The last dimension in `dims` is cut to its half-spectrum length `n // 2 + 1`. The result is a complex pair.

```text
fft.rfftn(input, s?, dims?, norm?) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({
    { { 1, 0 }, { 0, 0 } },
    { { 0, 0 }, { 0, 0 } },
})
local out = LewaTorch.fft.rfftn(x)
print(table.concat(out.real.shape, " "))        -- 2 2 2
print(table.concat(out.real:to_table(), " "))   -- 1 1 1 1 1 1 1 1
```

:::warning[Gotchas]

- The input must be a real tensor. A complex pair raises `fft.rfftn: input must be a real Tensor`.
- The half spectrum is taken on the last dimension in `dims`, not always the last dimension of the tensor.

:::

:::note[Note]

- `s` is a table with one length per transformed dimension, or a single number for a one-dimension `dims`.

:::

### irfftn(input, s?, dims?, norm?)

**Use case:** Rebuild a real tensor from an `rfftn` half spectrum.

`LewaTorch.fft.irfftn` mirrors the half spectrum on the last dimension in `dims` and runs the inverse transform on every listed dimension. It returns a real tensor.

```text
fft.irfftn(input, s?, dims?, norm?) -> Tensor
```

```lua
local spectrum = {
    real = LewaTorch.tensor({
        { { 1, 1 }, { 1, 1 } },
        { { 1, 1 }, { 1, 1 } },
    }),
    imag = LewaTorch.tensor({
        { { 0, 0 }, { 0, 0 } },
        { { 0, 0 }, { 0, 0 } },
    }),
}
local out = LewaTorch.fft.irfftn(spectrum)
local values = out:to_table()
print(table.concat(out.shape, " "))             -- 2 2 2
print(string.format("%.1f", values[1]))         -- 1.0
```

:::warning[Gotcha]

- The half spectrum must be long enough for the requested output length, or the mirror step raises `fft.irfft: n is too small for the half spectrum`.

:::

:::note[Notes]

- When `s` is omitted, the last dimension in `dims` becomes `(size - 1) * 2`.
- `dims` defaults to every dimension.

:::

### hfft(input, n?, dim?, norm?)

**Use case:** Turn a Hermitian-symmetric spectrum into a real signal.

A Hermitian spectrum is a frequency list whose second half is the mirror image of the first half with the imaginary signs flipped. `LewaTorch.fft.hfft` accepts such a spectrum, as a complex pair or a real tensor treated as a pair with zero imaginary part, and returns a real tensor. When `n` is omitted, the output length along `dim` is `(m - 1) * 2`, where `m` is the input length along `dim`.

```text
fft.hfft(input, n?, dim?, norm?) -> Tensor
```

```lua
local spectrum = {
    real = LewaTorch.tensor({ 1, 1, 1 }),
    imag = LewaTorch.tensor({ 0, 0, 0 }),
}
local out = LewaTorch.fft.hfft(spectrum)
local values = out:to_table()
print(table.concat(out.shape, " "))             -- 4
print(string.format("%.1f", values[1]))         -- 1.0
```

:::warning[Gotcha]

- `n` defaults to `(m - 1) * 2`. A value that is too small raises `fft.irfft: n is too small for the half spectrum`.

:::

:::note[Notes]

- The result is a real tensor, not a pair.
- `ihfft` is the reverse direction.

:::

### ihfft(input, n?, dim?, norm?)

**Use case:** Turn a real signal into its half spectrum in the Hermitian form.

`LewaTorch.fft.ihfft` accepts a real tensor only. It computes the one-sided real transform and flips the sign of the imaginary part, so the result is a complex pair with the conjugate of `rfft`.

```text
fft.ihfft(input, n?, dim?, norm?) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({ 1, 0, 0, 0 })
local out = LewaTorch.fft.ihfft(x)
print(table.concat(out.real.shape, " "))        -- 3
print(table.concat(out.real:to_table(), " "))   -- 1 1 1
```

:::tip[Tip]

- Use `hfft` to go back to a real signal.

:::

:::warning[Gotcha]

- The input must be a real tensor. A complex pair raises `fft.ihfft: input must be a real Tensor`.

:::

:::note[Note]

- The output length is `n // 2 + 1` when `n` is given or when it defaults to the input length.

:::

### hfft2(input, s?, dim?, norm?)

**Use case:** Turn a 2-D Hermitian spectrum into a real 2-D grid.

`LewaTorch.fft.hfft2` applies the Hermitian transform over the last two dimensions by default. It accepts a complex pair or a real tensor and returns a real tensor.

```text
fft.hfft2(input, s?, dim?, norm?) -> Tensor
```

```lua
local spectrum = LewaTorch.tensor({ { 1, 1, 1 }, { 1, 1, 1 } })
local out = LewaTorch.fft.hfft2(spectrum)
local values = out:to_table()
print(table.concat(out.shape, " "))             -- 2 4
print(string.format("%.1f", values[1]))         -- 1.0
```

:::warning[Gotchas]

- The input needs at least two dimensions.
- `s` must be a table for the two-default-dimension case.

:::

:::note[Note]

- With no `s`, the last transformed dimension doubles from `(size - 1) * 2`, so a length-3 spectrum dimension becomes length 4.

:::

### ihfft2(input, s?, dim?, norm?)

**Use case:** Turn a real 2-D grid into a half spectrum in Hermitian form.

`LewaTorch.fft.ihfft2` accepts a real tensor only, transforms the last two dimensions by default, and returns a complex pair with the imaginary sign flipped from `rfft2`.

```text
fft.ihfft2(input, s?, dim?, norm?) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({ { 1, 0 }, { 0, 0 } })
local out = LewaTorch.fft.ihfft2(x)
print(table.concat(out.real.shape, " "))        -- 2 2
print(table.concat(out.real:to_table(), " "))   -- 1 1 1 1
```

:::warning[Gotcha]

- The input must be a real tensor. A complex pair raises `fft.ihfft2: input must be a real Tensor`.

:::

:::note[Note]

- The half spectrum is taken on the last dimension of the two transformed dimensions.

:::

### hfftn(input, s?, dims?, norm?)

**Use case:** Turn an N-D Hermitian spectrum into a real tensor.

`LewaTorch.fft.hfftn` is the general Hermitian transform. It transforms every dimension in `dims`, or every dimension of the input when `dims` is omitted. It accepts a complex pair or a real tensor and returns a real tensor.

```text
fft.hfftn(input, s?, dims?, norm?) -> Tensor
```

```lua
local spectrum = LewaTorch.tensor({ { { 1, 1, 1 } } })
local out = LewaTorch.fft.hfftn(spectrum)
local values = out:to_table()
print(table.concat(out.shape, " "))             -- 1 1 4
print(string.format("%.1f", values[1]))         -- 1.0
```

:::note[Notes]

- With no `s`, the last dimension doubles from `(size - 1) * 2`.
- `s` is a table with one target length per transformed dimension.
- `ihfftn` is the reverse direction.

:::

### ihfftn(input, s?, dims?, norm?)

**Use case:** Turn an N-D real tensor into a half spectrum in Hermitian form.

`LewaTorch.fft.ihfftn` accepts a real tensor only. It transforms every dimension in `dims` (default: all dimensions), keeps the half spectrum on the last transformed dimension, and flips the imaginary sign from `rfftn`.

```text
fft.ihfftn(input, s?, dims?, norm?) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({ { { 1, 0 } } })
local out = LewaTorch.fft.ihfftn(x)
print(table.concat(out.real.shape, " "))        -- 1 1 2
print(table.concat(out.real:to_table(), " "))   -- 1 1
```

:::warning[Gotcha]

- The input must be a real tensor. A complex pair raises `fft.ihfftn: input must be a real Tensor`.

:::

:::note[Note]

- The half spectrum is taken on the last dimension of `dims`.

:::

### fftshift(input, dim?)

**Use case:** Move the zero-frequency entry from the first position to the center of the spectrum.

Transforms put the zero frequency at position `1`. `LewaTorch.fft.fftshift` rotates each chosen dimension by `n // 2`, so the zero frequency lands in the middle. It accepts a real tensor or a complex pair and returns the same kind of value. It does not change the shape or the dtype. When you pass no `dim`, every dimension is shifted. `dim` can be one number or a table of dimension numbers.

```text
fft.fftshift(input, dim?) -> Tensor | ComplexTensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3, 4 })
local shifted = LewaTorch.fft.fftshift(x)
print(table.concat(shifted:to_table(), " "))    -- 3 4 1 2
```

:::note[Notes]

- The shift is a copy, not a view. The input tensor is not changed.
- An odd length shifts by `n // 2` too. For length 5, the shift is 2.
- It accepts a complex pair and shifts both parts by the same amount.

:::

### ifftshift(input, dim?)

**Use case:** Move the centered zero frequency back to the first position.

`LewaTorch.fft.ifftshift` is the inverse of `fftshift`. It rotates each chosen dimension by `(n + 1) // 2`. For even lengths this equals the shift of `fftshift`; for odd lengths the direction differs, so the two functions are true inverses.

```text
fft.ifftshift(input, dim?) -> Tensor | ComplexTensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3, 4, 5 })
local shifted = LewaTorch.fft.ifftshift(x)
print(table.concat(shifted:to_table(), " "))    -- 3 4 5 1 2
```

:::note[Notes]

- `dim` defaults to every dimension. It accepts a number or a table of numbers.
- Works on a real tensor or a complex pair, and keeps the shape and dtype.

:::

### fftfreq(n, d?, dtype?)

**Use case:** List the frequency (in cycles per unit time) of each entry of an N-point spectrum.

`LewaTorch.fft.fftfreq` returns a 1-D tensor of length `n` with the frequency of each position of an `n`-point transform. `d` is the spacing between samples and defaults to `1`. The first half holds non-negative frequencies; the upper half holds negative frequencies.

```text
fft.fftfreq(n: number, d?: number, dtype?: DTypeSpec) -> Tensor
```

```lua
local bins = LewaTorch.fft.fftfreq(4)
print(table.concat(bins.shape, " "))            -- 4
print(table.concat(bins:to_table(), " "))       -- 0 0.25 -0.5 -0.25
```

:::tip[Tips]

- The default dtype is `Float32`. Pass a dtype name or an `Enums.DType` value to change it.
- For a real-input half spectrum, use `rfftfreq`.

:::

:::warning[Gotchas]

- `n` must be a positive whole number. Otherwise it raises `fft.fftfreq: n must be a positive integer`.
- `d` must not be zero. Otherwise it raises `fft.fftfreq: d must be non-zero`.

:::

### rfftfreq(n, d?, dtype?)

**Use case:** List the frequencies of the half spectrum that `rfft` returns for an N-point input.

`LewaTorch.fft.rfftfreq` returns a 1-D tensor of length `n // 2 + 1`. Every value is non-negative and equals `k / (n * d)` for position `k` (counted from zero).

```text
fft.rfftfreq(n: number, d?: number, dtype?: DTypeSpec) -> Tensor
```

```lua
local bins = LewaTorch.fft.rfftfreq(4)
print(table.concat(bins.shape, " "))            -- 3
print(table.concat(bins:to_table(), " "))       -- 0 0.25 0.5
```

:::warning[Gotchas]

- `n` must be a positive whole number, or it raises `fft.rfftfreq: n must be a positive integer`.
- `d` must not be zero, or it raises `fft.rfftfreq: d must be non-zero`.

:::

:::note[Note]

- The default dtype is `Float32`.

:::

## Signal windows

Every window function returns a 1-D tensor of length `window_length` with dtype `Float32` by default. `window_length` must be a positive whole number, and a length of `1` returns the single value `1`. The `dtype` argument accepts a dtype name or an `Enums.DType` value.

### hann_window(window_length, periodic?, dtype?)

**Use case:** The common default window for spectral analysis. It tapers smoothly to zero at the ends.

`LewaTorch.signal.hann_window` computes `0.5 - 0.5 * cos(2 * pi * k / denom)` for position `k` from `0` to `window_length - 1`. `periodic` defaults to `true`, which uses `denom = window_length`. Pass `periodic = false` to use `denom = window_length - 1`.

```text
signal.hann_window(window_length: number, periodic?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.hann_window(4)
print(table.concat(w.shape, " "))               -- 4
print(table.concat(w:to_table(), " "))          -- 0 0.5 1 0.5
```

:::tip[Tip]

- Use the symmetric form (`periodic = false`) when the window itself is the filter design.

:::

:::note[Note]

- The periodic form is the default. It is the usual choice before an FFT of frames.

:::

### hamming_window(window_length, periodic?, alpha?, beta?, dtype?)

**Use case:** A window with a smaller edge value than the Hann window. It keeps more of the signal near the ends.

`LewaTorch.signal.hamming_window` computes `alpha - beta * cos(2 * pi * k / denom)`. `alpha` defaults to `0.54` and `beta` defaults to `0.46`. `periodic` defaults to `true`.

```text
signal.hamming_window(window_length: number, periodic?: boolean, alpha?: number, beta?: number, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.hamming_window(4)
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 4
print(string.format("%.2f %.2f", values[1], values[3])) -- 0.08 1.00
```

:::tip[Tip]

- `periodic` defaults to `true`. Pass `periodic = false` for the symmetric form.

:::

:::note[Note]

- The ends are not zero: the first value is about `0.08`.

:::

### blackman_window(window_length, periodic?, dtype?)

**Use case:** A window with lower side lobes than Hann or Hamming. Use it when distant frequencies must stay small.

`LewaTorch.signal.blackman_window` computes `0.42 - 0.5 * cos(x) + 0.08 * cos(2 * x)` with `x = 2 * pi * k / denom`. `periodic` defaults to `true`.

```text
signal.blackman_window(window_length: number, periodic?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.blackman_window(4)
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 4
print(string.format("%.2f %.2f", values[2], values[3])) -- 0.34 1.00
```

:::tip[Tip]

- `periodic` defaults to `true`. Pass `periodic = false` for the symmetric form.

:::

:::note[Note]

- The window reaches `1` at the center and nearly `0` at the ends.

:::

### bartlett_window(window_length, periodic?, dtype?)

**Use case:** A simple triangular window. It is easy to reason about and has zero values at both ends.

`LewaTorch.signal.bartlett_window` computes `1 - abs(2 * k / denom - 1)`. `periodic` defaults to `true`.

```text
signal.bartlett_window(window_length: number, periodic?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.bartlett_window(4)
print(table.concat(w.shape, " "))               -- 4
print(table.concat(w:to_table(), " "))          -- 0 0.5 1 0.5
```

:::note[Notes]

- The first value is exactly `0` for the default periodic form.
- `periodic` defaults to `true`.

:::

### kaiser_window(window_length, periodic?, beta?, dtype?)

**Use case:** A window whose shape you can tune with `beta`.

`LewaTorch.signal.kaiser_window` computes a Kaiser window from the Bessel `i0` function. `beta` defaults to `12.0`. `periodic` defaults to `true`.

```text
signal.kaiser_window(window_length: number, periodic?: boolean, beta?: number, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.kaiser_window(4)
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 4
print(string.format("%.2f", values[3]))         -- 1.00
```

:::tip[Tip]

- Raise `beta` for a narrower, more tapered window; lower it for a flatter window.

:::

:::note[Notes]

- The center value is `1`; the value divided by the denominator is the same number, so it prints as `1.00`.
- `periodic` defaults to `true`.

:::

### cosine_window(window_length, sym?, dtype?)

**Use case:** A smooth half-cosine window.

`LewaTorch.signal.cosine_window` computes `sin(pi * (k + 0.5) / denom)` with `k` from `0` to `window_length - 1`. `sym` defaults to `true`, which uses `denom = window_length`. Passing `sym = false` uses `window_length + 1` when the length is greater than `1`.

```text
signal.cosine_window(window_length: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.cosine_window(4)
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 4
print(string.format("%.4f %.4f", values[1], values[2])) -- 0.3827 0.9239
```

:::note[Notes]

- The values are never zero; the smallest value is near `0.38` for length 4.
- For length 1, the result is always `{1}`.

:::

### exponential_window(window_length, center?, tau?, sym?, dtype?)

**Use case:** A window that falls off exponentially from a center point.

`LewaTorch.signal.exponential_window` computes `exp(-abs(k - center) / tau)`. `tau` defaults to `1.0` and must be greater than `0`. `sym` defaults to `true`, and then `center` defaults to `(window_length - 1) / 2`. When `sym = false` and the length is greater than 1, `center` defaults to `window_length / 2`.

```text
signal.exponential_window(window_length: number, center?: number, tau?: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.exponential_window(4)
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 4
print(string.format("%.4f %.4f", values[1], values[2])) -- 0.2231 0.6065
```

:::warning[Gotchas]

- With the default `sym = true`, passing a `center` raises `exponential_window: center must be nil for symmetric windows`. Pass `sym = false` when you set `center`.
- A non-positive `tau` raises `exponential_window: tau must be > 0`.
- A non-number `center` raises `exponential_window: center must be a number`.

:::

### gaussian_window(window_length, std, sym?, dtype?)

**Use case:** A smooth bell-shaped window. `std` controls how wide the bell is.

`LewaTorch.signal.gaussian_window` computes `exp(-0.5 * ((k - shift) / std)^2)`. `std` is required and must be greater than `0`. `sym` defaults to `true`, and then `shift = (window_length - 1) / 2`. With `sym = false`, `shift = window_length / 2`.

```text
signal.gaussian_window(window_length: number, std: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.gaussian_window(3, 1)
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 3
print(string.format("%.4f %.1f", values[1], values[2])) -- 0.6065 1.0
```

:::warning[Gotcha]

- A `std` of zero or less raises `gaussian_window: std must be > 0`.

:::

:::note[Note]

- Larger `std` gives a wider window. Smaller `std` gives a narrower one.

:::

### general_cosine_window(window_length, a, sym?, dtype?)

**Use case:** Build a custom cosine-sum window from your own coefficients.

`LewaTorch.signal.general_cosine_window` computes the sum over `j` from `0` to `#a - 1` of `(-1)^j * a[j + 1] * cos(2 * pi * j * k / denom)`. `a` must be a non-empty table of numbers. `sym` defaults to `true`, which uses `denom = window_length - 1`; `sym = false` uses `window_length`.

```text
signal.general_cosine_window(window_length: number, a: {number}, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.general_cosine_window(4, { 0.5, 0.5 })
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 4
print(string.format("%.2f", values[2]))         -- 0.75
```

:::warning[Gotchas]

- An empty `a` table raises `general_cosine_window: a must be a non-empty table of coefficients`.
- A non-number entry raises `general_cosine_window: coefficient <index> must be a number`.

:::

:::note[Note]

- The signs alternate: the first coefficient is added, the second is subtracted, the third is added, and so on.

:::

### general_hamming_window(window_length, alpha, sym?, dtype?)

**Use case:** A Hamming-style window with your own mix of the two coefficients.

`LewaTorch.signal.general_hamming_window` calls `general_cosine_window` with the coefficient table `{ alpha, 1 - alpha }`. `alpha` must be a number. `sym` defaults to `true`.

```text
signal.general_hamming_window(window_length: number, alpha: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.general_hamming_window(4, 0.54)
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 4
print(string.format("%.2f", values[2]))         -- 0.77
```

:::warning[Gotcha]

- A non-number `alpha` raises `general_hamming_window: alpha must be a number`.

:::

:::note[Note]

- `alpha = 0.54` gives the usual Hamming window.

:::

### lanczos_window(window_length, sym?, dtype?)

**Use case:** A sinc-shaped window from the Lanczos filter family.

`LewaTorch.signal.lanczos_window` computes a sinc function of `2 * (k - shift) / denom`, where `denom = window_length - 1` and `shift = denom / 2` for the default `sym = true`. With `sym = false`, `denom = window_length`. The sinc function is `sin(pi * x) / (pi * x)`, and it equals `1` when `x = 0`.

```text
signal.lanczos_window(window_length: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.lanczos_window(4)
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 4
print(string.format("%.4f", values[2]))         -- 0.8270
```

:::note[Notes]

- The end values are close to zero but not exactly zero.
- The center value is `1` for odd lengths.

:::

### nuttall_window(window_length, sym?, dtype?)

**Use case:** A four-term cosine window with very low side lobes.

`LewaTorch.signal.nuttall_window` calls `general_cosine_window` with the fixed coefficients `{ 0.3635819, 0.4891775, 0.1365995, 0.0106411 }`. `sym` defaults to `true`.

```text
signal.nuttall_window(window_length: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.nuttall_window(4)
local values = w:to_table()
print(table.concat(w.shape, " "))               -- 4
print(string.format("%.4f", values[2]))         -- 0.5292
```

:::note[Notes]

- The end values are very small but not exactly zero.
- `sym` defaults to `true`, which uses `window_length - 1` as the denominator.

:::

## Window aliases

`LewaTorch.signal.windows` holds short names for the twelve window functions. Each alias points to the same function as its matching `*_window` name, so it takes the same arguments and returns the same values.

### signal.windows.hann(window_length, periodic?, dtype?)

**Use case:** Short alias for `hann_window`.

```text
signal.windows.hann(window_length: number, periodic?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.hann(4)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.hann_window`.

:::

### signal.windows.hamming(window_length, periodic?, alpha?, beta?, dtype?)

**Use case:** Short alias for `hamming_window`.

```text
signal.windows.hamming(window_length: number, periodic?: boolean, alpha?: number, beta?: number, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.hamming(4)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.hamming_window`.

:::

### signal.windows.blackman(window_length, periodic?, dtype?)

**Use case:** Short alias for `blackman_window`.

```text
signal.windows.blackman(window_length: number, periodic?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.blackman(4)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.blackman_window`.

:::

### signal.windows.bartlett(window_length, periodic?, dtype?)

**Use case:** Short alias for `bartlett_window`.

```text
signal.windows.bartlett(window_length: number, periodic?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.bartlett(4)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.bartlett_window`.

:::

### signal.windows.kaiser(window_length, periodic?, beta?, dtype?)

**Use case:** Short alias for `kaiser_window`.

```text
signal.windows.kaiser(window_length: number, periodic?: boolean, beta?: number, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.kaiser(4)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.kaiser_window`.

:::

### signal.windows.cosine(window_length, sym?, dtype?)

**Use case:** Short alias for `cosine_window`.

```text
signal.windows.cosine(window_length: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.cosine(4)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.cosine_window`.

:::

### signal.windows.exponential(window_length, center?, tau?, sym?, dtype?)

**Use case:** Short alias for `exponential_window`.

```text
signal.windows.exponential(window_length: number, center?: number, tau?: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.exponential(4)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.exponential_window`.

:::

### signal.windows.gaussian(window_length, std, sym?, dtype?)

**Use case:** Short alias for `gaussian_window`.

```text
signal.windows.gaussian(window_length: number, std: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.gaussian(4, 1)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.gaussian_window`. `std` is required.

:::

### signal.windows.general_cosine(window_length, a, sym?, dtype?)

**Use case:** Short alias for `general_cosine_window`.

```text
signal.windows.general_cosine(window_length: number, a: {number}, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.general_cosine(4, { 0.5, 0.5 })
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.general_cosine_window`. `a` is required.

:::

### signal.windows.general_hamming(window_length, alpha, sym?, dtype?)

**Use case:** Short alias for `general_hamming_window`.

```text
signal.windows.general_hamming(window_length: number, alpha: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.general_hamming(4, 0.54)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.general_hamming_window`. `alpha` is required.

:::

### signal.windows.lanczos(window_length, sym?, dtype?)

**Use case:** Short alias for `lanczos_window`.

```text
signal.windows.lanczos(window_length: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.lanczos(4)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.lanczos_window`.

:::

### signal.windows.nuttall(window_length, sym?, dtype?)

**Use case:** Short alias for `nuttall_window`.

```text
signal.windows.nuttall(window_length: number, sym?: boolean, dtype?: DTypeSpec) -> Tensor
```

```lua
local w = LewaTorch.signal.windows.nuttall(4)
print(table.concat(w.shape, " "))               -- 4
```

:::note[Note]

- This is the same function as `LewaTorch.signal.nuttall_window`.

:::

## STFT and ISTFT

### stft(input, n_fft, hop_length?, win_length?, window?, center?, pad_mode?, normalized?, onesided?, return_complex?)

**Use case:** Turn a 1-D signal into a grid of frequency amounts over time.

`LewaTorch.signal.stft` cuts the signal into overlapping frames of `n_fft` samples, multiplies each frame by `window`, and runs a real transform on each frame. It returns a complex pair with shape `{freqs, frames}`. `freqs` is `n_fft // 2 + 1` unless `onesided = false`, which gives `n_fft`. `frames` is `1 + (paddedLength - n_fft) // hop_length`.

- `hop_length` defaults to `n_fft // 4`, raised to at least `1`.
- `win_length` defaults to `n_fft` and must be in `1..n_fft`.
- `window` can be a tensor or a table of numbers. It must be `win_length` or `n_fft` long and is a list of ones when omitted.
- `center` defaults to `true`. It pads both ends by `n_fft // 2` samples.
- `pad_mode` defaults to `"reflect"`. It also accepts `"constant"` (zero padding) and `"replicate"` (edge values).
- `normalized` scales each entry by `1 / sqrt(n_fft)` when it is `true`.
- `onesided` keeps the half spectrum when it is `true` or omitted.
- `return_complex` is accepted for call-shape compatibility. The result is always a complex pair, because LewaTorch has no complex dtype.

```text
signal.stft(input: Tensor, n_fft: number, hop_length?: number, win_length?: number, window?: Tensor | {number}, center?: boolean, pad_mode?: string, normalized?: boolean, onesided?: boolean, return_complex?: boolean) -> ComplexTensor
```

```lua
local x = LewaTorch.tensor({ 1, 2, 3, 4 })
local spec = LewaTorch.signal.stft(x, 2)
print(table.concat(spec.real.shape, " "))       -- 2 5
```

:::warning[Gotchas]

- The input must be 1-D in this build. A 2-D tensor raises `signal.stft: input must be 1-D in this build`.
- `n_fft` must be a positive whole number, or it raises `signal.stft: n_fft must be a positive integer`.
- `win_length` outside `1..n_fft` raises `signal.stft: win_length must be in 1..n_fft`.
- A window tensor or table with the wrong length raises `stft: window length does not match win_length/n_fft`.

:::

:::note[Notes]

- A short input is padded with zeros at the end to `n_fft` before framing.
- The result dtype is `Float64` when the input is `Float64`. Otherwise it is `Float32`.

:::

### istft(input, n_fft, hop_length?, win_length?, window?, center?, length?, normalized?, onesided?)

**Use case:** Add STFT frames back together into one 1-D signal.

`LewaTorch.signal.istft` takes a complex pair (or a real tensor treated as a pair with zero imaginary part) with shape `{freqs, frames}`. It rebuilds each frame with the inverse real transform, multiplies by the same window, overlaps the frames by `hop_length`, and divides each output position by the sum of the squared window values there. It returns a real 1-D tensor.

- `hop_length` defaults to `n_fft // 4`, raised to at least `1`.
- `win_length` defaults to `n_fft`. `window` defaults to all ones.
- `center` defaults to `true`. In that case the padded edges are removed: the output is trimmed by `n_fft // 2` at each end. Pass `center = false` when you did not center during `stft`.
- `length` sets the exact number of output samples. Without it, the untrimmed length is `(frames - 1) * hop_length + n_fft`.
- `normalized` must match the `stft` call. It scales by `sqrt(n_fft)` when it is `true`.
- `onesided` is accepted in the signature but the reconstruction takes the frequency count from the input shape.

```text
signal.istft(input: Tensor | ComplexTensor, n_fft: number, hop_length?: number, win_length?: number, window?: Tensor | {number}, center?: boolean, length?: number, normalized?: boolean, onesided?: boolean) -> Tensor
```

```lua
local spec = {
    real = LewaTorch.tensor({ { 2 }, { 0 } }),
    imag = LewaTorch.tensor({ { 0 }, { 0 } }),
}
local out = LewaTorch.signal.istft(spec, 2, 1, nil, nil, false)
print(table.concat(out.shape, " "))             -- 2
print(table.concat(out:to_table(), " "))        -- 1 1
```

:::tip[Tip]

- Use the same `n_fft`, `hop_length`, `win_length`, `window`, `center`, and `normalized` values that you used in `stft`.

:::

:::warning[Gotchas]

- The input must be 2-D with shape `{freqs, frames}`. Otherwise it raises `signal.istft: input must have shape {freqs, frames}`.
- A window length that is not `win_length` or `n_fft` raises the same `stft: window length does not match win_length/n_fft` error.

:::

:::note[Note]

- Positions where the squared window sum is at most `1e-12` keep the accumulated value without division.

:::

## Combine the methods

The examples in this section mix functions from both namespaces. Mixing is not allowed in the individual sections above.

### Window a signal, then transform it

```lua
local x = LewaTorch.tensor({ 1, 2, 3, 4 })
local window = LewaTorch.signal.hann_window(4)
local spec = LewaTorch.fft.rfft(x * window)
print(table.concat(spec.real.shape, " "))       -- 3
```

### Round trip with fft and ifft

```lua
local x = LewaTorch.tensor({ 1, 2, 3, 4 })
local spectrum = LewaTorch.fft.fft(x)
local back = LewaTorch.fft.ifft(spectrum)
print(back.real:allclose(x, 1e-4, 1e-4))        -- true
```

### Round trip with stft and istft

```lua
local x = LewaTorch.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 })
local window = LewaTorch.signal.hann_window(4)
local spec = LewaTorch.signal.stft(x, 4, 1, nil, window)
local rebuilt = LewaTorch.signal.istft(spec, 4, 1, nil, window, true, 8)
print(table.concat(rebuilt.shape, " "))         -- 8
```

### Make frequency bins and center them

```lua
local bins = LewaTorch.fft.fftfreq(4)
local shifted = LewaTorch.fft.fftshift(bins)
print(table.concat(shifted:to_table(), " "))    -- -0.5 -0.25 0 0.25
```

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `fft.fft: real and imag shapes differ` | The two tensors in a complex pair have different shapes. | Give `real` and `imag` the same shape. |
| `fft.rfft: input must be a real Tensor` (or `rfftn`, `ihfft`, `ihfftn`, `ihfft2`) | A complex pair was passed to a real-input transform. | Pass a real tensor, or use `fft`/`ifft`/`fftn` for pairs. |
| `fft: norm must be 'backward', 'forward', or 'ortho'` | A wrong `norm` string. | Use `"backward"`, `"forward"`, or `"ortho"`. |
| `fft: transform length must be a positive integer` | `n` or `s` is zero, negative, or not a whole number. | Pass a positive whole number, or leave it out. |
| `fft.irfft: n is too small for the half spectrum` | `n` is smaller than `2 * (m - 1)` for an input length `m`. | Omit `n` (it computes `(m - 1) * 2`) or pass a larger `n`. |
| `signal.stft: input must be 1-D in this build` | A 2-D tensor was passed to `stft`. | Pass a 1-D signal. |
| `signal.stft: win_length must be in 1..n_fft` | `win_length` is larger than `n_fft`. | Lower `win_length` or raise `n_fft`. |
| `stft: window length does not match win_length/n_fft` | The window tensor or table is the wrong length. | Make the window length equal `win_length` or `n_fft`. |
| `general_cosine_window: a must be a non-empty table of coefficients` | `a` is missing, empty, or not a table. | Pass a table of numbers such as `{ 0.5, 0.5 }`. |
| `gaussian_window: std must be > 0` | `std` is zero or negative. | Pass a positive `std`. |
| `exponential_window: center must be nil for symmetric windows` | `center` was set while `sym` is `true` (the default). | Pass `sym = false`, or leave `center` out. |
| Window edge values are not zero | The periodic form is the default for several windows. | Pass `periodic = false` (or `sym = false`) when you need the symmetric form. |

## Next steps

- [Namespaces hub](./namespaces.md): conventions shared by all namespaces.
- [Random numbers](./namespaces-random.md): seeding and random tensor functions.
- [Linear algebra namespace](./namespaces-linalg.md): matrix decompositions and solves.
- [Tensors](./tensors.md): tensor creation, shapes, and basic operations.
- [Reference](./reference.md): the full signature index.
