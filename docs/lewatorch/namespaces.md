---
description: "Find the LewaTorch helper namespaces for special functions, FFT, signal windows, linear algebra, random numbers, distributions, constraints, transforms, and root math helpers."
---

# Namespaces and Helpers

LewaTorch puts most tensor math on the `Tensor` type. Some math does not belong to a single tensor. Examples are matrix decompositions, Fourier transforms, and probability objects. That math lives in namespace tables such as `LewaTorch.special` and `LewaTorch.linalg`.

A namespace is a table that groups functions by topic. You call a namespace function with a dot: `LewaTorch.special.erf(x)`. This page explains what each namespaces does. Each namespace has its own guide.

:::info[Script setup]

Every example on this page assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
```

:::

## Which namespace do I need?

| Namespace | Use it for | Guide |
| --- | --- | --- |
| `LewaTorch.special` | Math functions from probability, statistics, and physics. | [Special functions](./namespaces-special.md) |
| `LewaTorch.fft` | Fourier transforms and frequency bins. | [FFT and signal](./namespaces-fft-signal.md) |
| `LewaTorch.signal` | Window functions, STFT, and inverse STFT. | [FFT and signal](./namespaces-fft-signal.md) |
| `LewaTorch.linalg` | Determinants, inverses, decompositions, solves, and norms. | [Linear algebra namespace](./namespaces-linalg.md) |
| `LewaTorch.random` | Repeatable random numbers and random tensors. | [Random numbers](./namespaces-random.md) |
| `LewaTorch.distributions` | Probability distributions such as `Normal` and `Categorical`. | [Distributions, constraints, and transforms](./namespaces-distributions.md) |
| `LewaTorch.constraints` | Checks that a value is in a valid range. | [Distributions, constraints, and transforms](./namespaces-distributions.md) |
| `LewaTorch.transforms` | Reversible maps that move values between spaces. | [Distributions, constraints, and transforms](./namespaces-distributions.md) |
| Root helpers: math, shape, and indexing | Shortcut functions such as `LewaTorch.abs` and `LewaTorch.cat`. | [Root math helpers](./namespaces-root-math.md), [Root reductions](./namespaces-root-reductions.md), and [Root tensor helpers](./namespaces-root-tensors.md) |

## Shared rules

- Most functions take a `Tensor`, not a plain number. Wrap a number first: `LewaTorch.tensor({ 0.5 })`. The exceptions say so in their own section (for example, `xlogy` accepts a number as its second argument).
- Most functions return a new `Tensor` with the same shape as the input. A binary function broadcasts its two inputs.
- Dimensions are 1-based. Dimension `1` is the first dimension.
- Many namespace functions also have a root alias. For example, `LewaTorch.erf(x)` is the same function as `LewaTorch.special.erf(x)`. See the [Reference](./reference.md) for the root alias list.
- Root helpers also cover common tensor operations. Each one has its own subsection in the root helper guides.

## A quick example

```lua
local x = LewaTorch.tensor({ 0.5 })
local p = LewaTorch.special.expit(x)
print(string.format("%.4f", p:item())) -- 0.6225
```

`expit` turns a value into a probability between `0` and `1`. The result has the same shape as the input.

## Next steps

- [Special functions](./namespaces-special.md): error functions, gamma functions, Bessel functions, and more.
- [FFT and signal](./namespaces-fft-signal.md): Fourier transforms, windows, and STFT.
- [Linear algebra namespace](./namespaces-linalg.md): matrix decompositions and solves.
- [Random numbers](./namespaces-random.md): seeding and random tensor factories.
- [Distributions, constraints, and transforms](./namespaces-distributions.md): probability objects.
- [Reference](./reference.md): the complete list of namespace functions and root helpers.
