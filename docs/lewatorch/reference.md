---
description: "Complete LewaTorch reference: enums, shared types, config tables, root API, all Tensor and FlowTensor methods, modules, models, and namespaces."
---

# LewaTorch Reference

This page is the lookup index for LewaTorch. It lists enums, shared types, config tables, root functions, all Tensor and FlowTensor methods, module classes, model signatures, data types, and namespace functions.

Version: `6.0.0`.

## Enums

`LewaTorch.Enums` is the same table as `LewaTorch.Types.Enums`. Values are symbols. Compare them with `==`.

```text
Device: CPU, Auto, CUDA, GPU
DType: Float16, Float32, Float64, BFloat16, Int8, Int16, Int32, Int64, Int128,
       UInt8, UInt16, UInt32, UInt64, UInt128, Bool
Representation: Native, Software, Packed
Reduce: Sum, Mean, Max, Min, Prod
PadMode: Zeros, Reflect, Replicate
Layout: Contiguous, Strided
TrainingMode: Train, Eval
AutogradMode: Enabled, Disabled, Inference
ReductionMode: KeepDim, Squeeze
Init: Zeros, Ones, Uniform, Normal, XavierUniform, XavierNormal, HeUniform, HeNormal, Orthogonal
Interpolation: Nearest, Linear, Bilinear, Bicubic
Padding: Valid, Same
Activation: ReLU, GELU, Sigmoid, Tanh, Softmax, LogSoftmax, SiLU
Optimizer: SGD, Adam, AdamW
ReductionAlgorithm: Auto, Naive, Pairwise, Kahan
RoundMode: HalfToEven, HalfToOdd, HalfUp, HalfDown, HalfAwayFromZero, HalfTowardZero
ExecutionMode: Eager, Capture, Compiled
KernelKind: Generic, Specialized, Fused
CacheMode: Disabled, Auto, Force
MemoryFormat: Contiguous, Strided, Preserve
OutputMode: Allocate, Explicit, InplaceSelf, Reuse
```

## Shared types and config tables

### GlobalConfig and TensorConfig

```text
GlobalConfig = {
    anomaly: boolean?,
    Parallel: { Workers: number? }?,
    DefaultDType: DType?,
    DefaultDevice: Device?,
    DefaultChunkSize: number?,
    operationYieldCount: number?,
}

TensorConfig = {
    dtype: DType?,
    device: Device?,
    requires_grad: boolean?,
    retain_grad: boolean?,
    Parallel: { Workers: number? }?,
    ChunkSize: number?,
    cast: boolean?,
    operationYieldCount: number?,
}
```

### Autograd and Tensor options

```text
BackwardOptions = {
    grad: Tensor?,
    cachePath: boolean?,
    retainGraph: boolean?,
    createGraph: boolean?,
}
```

`backward` also accepts the aliases `retain_graph` and `create_graph` inside the options table. An unknown option key raises `backward: unknown option '<key>'; expected grad, cachePath, retain_graph or create_graph`. See [Backward options](./autograd.md#backward).

```text
DataLoaderOptions = {
    shuffle: boolean?,
    drop_last: boolean?,
    seed: number?,
    collate_fn: ((DataBatch) -> DataBatch)?,
    batch_sampler: BatchSampler?,
    num_workers: number?,
    pin_memory: boolean?,
}
```

### Kernel types

```text
KernelSpec = {
    name: string,
    inputs: number,
    forward: (ctx: KernelNumericContext) -> ...KernelNumberTable,
    outputs: number?,
    backward: ((ctx: KernelNumericContext) -> ...KernelNumberTable)?,
    dtype: DType | DTypeName?,
    shape: KernelShapeSpec?,
    params: KernelParams?,
}

KernelNumericContext = {
    input: (index: number) -> KernelNumberTable,
    output: (index: number) -> KernelNumberTable,
    start: number,
    finish: number,
    numel: number,
    shape: Shape,
    outputShapes: {Shape},
    inputShapes: {Shape},
    params: KernelParams,
    outputIndex: number?,
    outputCount: number?,
}
```

`KernelShapeSpec` is `Shape | {Shape} | ((inputShapes: {Shape}) -> Shape | {Shape})`.
`KernelParams` is `{[string]: number | boolean | string | {number}}`.
`KernelNumberTable` is `{[number]: number}` with keys `0 .. numel-1`.

### Optimizer and scheduler state

```text
OptimizerState = {
    states: {[number]: Tensor | { m: Tensor, v: Tensor, max_v: Tensor?, t: number }},
    count: number,
    lr: number,
    momentum: number?,
    weight_decay: number?,
    betas: {number}?,
    eps: number?,
    decoupled: boolean?,
    nesterov: boolean?,
    amsgrad: boolean?,
    kind: string,
    strict: boolean?,
}

SchedulerState = {
    last: number?,
    step_size: number?,
    gamma: number?,
    base: number?,
    T_max: number?,
    eta_min: number?,
    warmup_steps: number?,
    patience: number?,
    factor: number?,
    best: number?,
    bad: number?,
    lr: number?,
    format: number,
    strict: boolean?,
}
```

### Flow config

```text
FlowConfig<T> = {
    elementConstructor: ((num: number) -> T)?,
    elementToNumber: ((obj: T) -> number)?,
    defaultValue: (() -> T)?,
    zero: T?,
    one: T?,
    differentiable: boolean?,
    metamethodAttempt: boolean?,
    operations: FlowOperations<T>?,
    autograd: FlowAutograd<T>?,
}

FlowOperations<T> = {
    add, sub, mul, div, pow, neg, conj, normalize, dot, cross, ...
}

FlowAutograd<T> = {
    backwardAdd, add, sub, mul, div, pow, neg, ...
}
```

### IO, diagnostics, and model types

```text
IOEntry = { name: string, tensor: Tensor }
IOValue = string | number | boolean | {number} | {string} | {boolean}
IOImport = { entries: {IOEntry}, metadata: {[string]: IOValue} }
GGUFExportConfig = {
    version: number?,
    metadata: {[string]: string | number | boolean}?,
    allowUpcast: boolean?,
}

BenchmarkStats = { iters: number, warmup: number, total: number, mean: number, min: number, max: number }
BenchmarkComparison = { a: BenchmarkStats, b: BenchmarkStats, speedup: number, faster: string }
SuggestWorkersOptions = { maxWorkers: number?, minElementsPerWorker: number? }

BitRangeResult = {
    min: number, max: number, bits: number, signed: boolean,
    isFloat: boolean, isInteger: boolean, isBoolean: boolean,
    label: string, smallestPositive: number?, epsilon: number?,
}

PackSpec = {
    kind: string,
    config: { [string]: number },
    weights: { [string]: { shape: {number}, data: {number} } }?,
    hash: string,
    description: string?,
    quant: string?,
    tensors: { { name: string, shape: {number} } }?,
    chunks: { string }?,
}
```

## Root API (`LewaTorch`)

### Creation

```text
LewaTorch.new(data, shape?, requires_grad?, dtype?) -> Tensor
LewaTorch.tensor(...)                                             -- alias of new
LewaTorch(...)                                                    -- alias of new; same args
LewaTorch.zeros(shape, requires_grad?, dtype?) -> Tensor
LewaTorch.ones(shape, requires_grad?, dtype?) -> Tensor
LewaTorch.full(shape, value, requires_grad?, dtype?) -> Tensor
LewaTorch.rand(shape, min?, max?, requires_grad?, dtype?) -> Tensor
LewaTorch.randn(shape, mean?, std?, requires_grad?, dtype?) -> Tensor
LewaTorch.randint(low, high, shape, requires_grad?, dtype?) -> Tensor
LewaTorch.arange(start, stop, step?, requires_grad?, dtype?) -> Tensor
LewaTorch.linspace(start, stop, steps, requires_grad?, dtype?) -> Tensor
LewaTorch.eye(n, requires_grad?, dtype?) -> Tensor
LewaTorch.from_buffer(buf, shape, requires_grad?, dtype?) -> Tensor
```

`rand` defaults to `[0, 1)`. `randn` defaults to mean 0 and standard deviation 1. `randint` is inclusive at `low` and exclusive at `high`. `arange` is exclusive at `stop`. `linspace` is inclusive at `stop`. `from_buffer` reads Float64 values in row-major order. `new`, `tensor`, and `LewaTorch(...)` share the same arguments. A Tensor in the `data` slot raises a named error. To copy a tensor, use `x:clone()` or `x()`.

### Shape, math, and loss helpers

```text
LewaTorch.cat(tensors: {Tensor}, dim: number): Tensor
LewaTorch.stack(tensors: {Tensor}, dim: number): Tensor
LewaTorch.einsum(equation: string, ...: Tensor): Tensor
LewaTorch.mse_loss(pred: Tensor, target: Tensor): Tensor
LewaTorch.l1_loss(pred: Tensor, target: Tensor): Tensor
LewaTorch.binary_cross_entropy(pred: Tensor, target: Tensor): Tensor
LewaTorch.kl_div(pred: Tensor, target: Tensor): Tensor
```

`cat`, `stack`, `mse_loss`, `l1_loss`, and `binary_cross_entropy` also accept `FlowTensor` inputs and return a `FlowTensor`.

### Checks, config, autograd, and seeding

```text
LewaTorch.is_tensor(v) -> boolean
LewaTorch.SetConfig(cfg: GlobalConfig) -> ()
LewaTorch.GetConfig() -> GlobalConfig                 -- copy
LewaTorch.no_grad() -> ()
LewaTorch.enable_grad() -> ()
LewaTorch.set_grad_enabled(flag: boolean) -> ()
LewaTorch.is_grad_enabled() -> boolean
LewaTorch.with_no_grad(fn) -> ...                      -- returns fn results
LewaTorch.with_grad(fn) -> ...                         -- returns fn results
LewaTorch.seed(n: number) -> ()                        -- integer 0..2147483647
LewaTorch.manual_seed(n: number) -> ()
LewaTorch.initial_seed() -> number
```

### Graphs, kernels, and serialization

```text
LewaTorch.Graph(fn) -> CompiledGraph
graph:execute(...Tensor) -> Tensor
graph(...Tensor) -> Tensor                             -- __call
graph:cacheSize() -> number
graph:clear() -> ()

LewaTorch.RegisterKernel(spec: KernelSpec) -> KernelCallable
LewaTorch.save(value, path?) -> buffer?
LewaTorch.load(source: buffer | string) -> SerializedValue
```

### Constants and namespace tables

```text
LewaTorch.Version = "6.0.0"
LewaTorch.All                                   -- slice sentinel
LewaTorch.Types                                  -- Type helpers, Types.Enums
LewaTorch.Enums                                  -- enum groups
LewaTorch.NN                                     -- NN functions
LewaTorch.Modules                                -- layer classes
LewaTorch.Module                                 -- base Module class
LewaTorch.Models                                 -- models, tokenizer, Zoo, Pretrained
LewaTorch.Data                                   -- datasets, loaders, samplers
LewaTorch.Flow                                   -- Flow registry
LewaTorch.IO                                     -- GGUF, ONNX
LewaTorch.Utils                                  -- Benchmark, BitRange, SizeString, SuggestWorkers
LewaTorch.Diagnostics                            -- Metrics, Timing, Watch
LewaTorch.debug                                  -- memory tools
LewaTorch.autograd                               -- grad, backward, Function, gradcheck, detect_anomaly
LewaTorch.amp                                    -- autocast, GradScaler
LewaTorch.func                                   -- grad, vmap, functional_call, jacrev, hessian
LewaTorch.testing                                -- assert_close, assert_equal
LewaTorch.special, fft, signal, linalg, random
LewaTorch.distributions, constraints, transforms
```

`LewaTorch.Types` provides `Types.Symbol(label)`, `Types.All`, `Types.Enums`, `Types.RoundModeNames`, `Types.DeviceEnum`, `Types.DTypeEnum`, and `Types.RepresentationEnum`.

## Tensor reference

Fields: `shape`, `strides`, `numel`, `ndim`, `offset`, `dtype`, `device`, `layout`, `memoryFormat`, `requires_grad`, `grad`, `_storageHandle`, `_customOutputIndex`, `_version`, `_destroyed`, `_retain_grad`, plus the signals `OnGradReady`, `OnDataChange`, `OnShapeChange`, `OnDestroy`, `OnBackwardComplete`, `OnOpRecorded`, and `OnAsyncComplete`.

Indexing:

```text
t[i]                                -- dim-1 index i, returns a view tensor
t[{ start, stop, step }]            -- slice of dim 1 (inclusive stop; positive step is a view)
t[{ All, stop, step }]              -- All or nil uses the default bound
t[{ { 1, 2, 1 }, 2 }]               -- multi-dim key: slice dim 1, pick index 2 on dim 2
t[{ { 1, 2, 1 }, { 1, 3, 2 } }]     -- multi-dim key: slice both dimensions
t[{ ... }] = scalar | Tensor        -- in-place slice write
t[i] = number                       -- flat write (negative counts from back)
```

A table key uses multi-dimension mode only when at least one entry is a slice table. `t[{ All, 2 }]` has no slice table, so it slices dimension 1 (rows `1` to `2`). To pick one column, use a slice table: `t[{ { 1, 2, 1 }, 2 }]`. See [Indexing and slicing](./tensors.md#indexing-and-slicing).

Operators: `+`, `-`, `*`, `/` with a tensor or number; `^` with a number; unary `-`; `==` returns a boolean; `#t` returns `numel`; `tostring(t)` returns the formatted summary. See [Operators and broadcasting](./tensors.md#operators-and-broadcasting).

Call syntax: `x()` with no arguments returns an independent copy, like `x:clone()`. Do not confuse it with the transpose method `x:t()` (listed as `t() -> Tensor` below). A call with arguments, or on a destroyed tensor, raises an error. See [Call a tensor: x()](./tensors.md#call-a-tensor-x).

### Tensor methods (254)

The list below is generated from `Types.Tensor` in `Types.luau`. Methods include creation helpers, in-place operations, reductions, indexing, autograd controls, and conversions. `to(dtype)` accepts a DType value or dtype name string.

Each method has its own beginner guide section. Start at [Tensors](./tensors.md), or jump to the topic pages: [Shape methods](./tensors-shape.md), [Basic math](./tensors-math-basic.md), [More math](./tensors-math-more.md), [Misc math](./tensors-math-misc.md), [Linear algebra](./tensors-linalg.md), [Reductions](./tensors-reductions.md), [Boolean and selection](./tensors-selection.md), and [Autograd](./autograd.md).

```text
destroy() -> ()
clone() -> Tensor
detach() -> Tensor
get(indices: Indices) -> number | UInt64Value | Int64Value | UInt128Value | Int128Value
set_(indices: Indices, value: number | UInt64Value | Int64Value | UInt128Value | Int128Value) -> ()
set_flat_(index: number, value: number | UInt64Value | Int64Value | UInt128Value | Int128Value) -> ()
item() -> number | UInt64Value | Int64Value | UInt128Value | Int128Value
fill_(value: number | UInt64Value | Int64Value | UInt128Value | Int128Value) -> Tensor
zero_() -> Tensor
copy_(source: Tensor) -> Tensor
contiguous() -> Tensor
is_contiguous() -> boolean
size(dim: number?) -> number
is_same_shape(other: Tensor) -> boolean
reshape(shape: Shape) -> Tensor
view(shape: Shape) -> Tensor
flatten(startDim: number?, endDim: number?) -> Tensor
transpose(dim0: number, dim1: number) -> Tensor
permute(order: Indices) -> Tensor
squeeze(dim: number?) -> Tensor
unsqueeze(dim: number) -> Tensor
expand(shape: Shape) -> Tensor
repeat_tensor(repeats: Indices) -> Tensor
repeat(...: number | {number}) -> Tensor
narrow(dim: number, start: number, length: number) -> Tensor
select(dim: number, index: number) -> Tensor
chunk(chunks: number, dim: number) -> {Tensor}
split(size: number, dim: number) -> {Tensor}
cat(others: {Tensor}, dim: number) -> Tensor
stack(others: {Tensor}, dim: number) -> Tensor
t() -> Tensor
add(other: Tensor | number) -> Tensor
sub(other: Tensor | number) -> Tensor
mul(other: Tensor | number) -> Tensor
div(other: Tensor | number) -> Tensor
pow(exponent: number) -> Tensor
neg() -> Tensor
abs() -> Tensor
sqrt() -> Tensor
exp() -> Tensor
log(base: number | Tensor?) -> Tensor
log2() -> Tensor
log10() -> Tensor
log1p() -> Tensor
sin() -> Tensor
cos() -> Tensor
tan() -> Tensor
sign() -> Tensor
floor() -> Tensor
ceil() -> Tensor
round(ndigits: number?, mode: RoundMode?) -> Tensor
frac() -> Tensor
reciprocal() -> Tensor
square() -> Tensor
clamp(min: number, max: number) -> Tensor
maximum(other: Tensor | number) -> Tensor
minimum(other: Tensor | number) -> Tensor
add_(other: Tensor | number) -> Tensor
sub_(other: Tensor | number) -> Tensor
mul_(other: Tensor | number) -> Tensor
div_(other: Tensor | number) -> Tensor
log_(base: number | Tensor?) -> Tensor
log2_() -> Tensor
log10_() -> Tensor
log1p_() -> Tensor
in_place(fn: (Tensor) -> ()) -> Tensor
matmul(other: Tensor) -> Tensor
dot(other: Tensor) -> Tensor
mv(vec: Tensor) -> Tensor
outer(other: Tensor) -> Tensor
bmm(other: Tensor) -> Tensor
addmm(mat1: Tensor, mat2: Tensor, alpha: number?, beta: number?) -> Tensor
hadamard(other: Tensor) -> Tensor
kron(other: Tensor) -> Tensor
diag(offset: number?) -> Tensor
triu(k: number?) -> Tensor
tril(k: number?) -> Tensor
frobenius() -> Tensor
cross(other: Tensor, dim: number?) -> Tensor
sum(dim: number?, keepdim: boolean?) -> Tensor
mean(dim: number?, keepdim: boolean?) -> Tensor
max(dim: number?, keepdim: boolean?) -> Tensor
min(dim: number?, keepdim: boolean?) -> Tensor
prod(dim: number?, keepdim: boolean?) -> Tensor
var(dim: number?, keepdim: boolean?, unbiased: boolean?) -> Tensor
std(dim: number?, keepdim: boolean?, unbiased: boolean?) -> Tensor
norm(p: number?, dim: number?, keepdim: boolean?) -> Tensor
cumsum(dim: number) -> Tensor
argmax(dim: number?, keepdim: boolean?) -> Tensor
argmin(dim: number?, keepdim: boolean?) -> Tensor
trace() -> Tensor
sum_expr(dim: Indices?, fn: (ctx: SumContext) -> number) -> Tensor
eq(other: Tensor | number) -> Tensor
ne(other: Tensor | number) -> Tensor
lt(other: Tensor | number) -> Tensor
le(other: Tensor | number) -> Tensor
gt(other: Tensor | number) -> Tensor
ge(other: Tensor | number) -> Tensor
all(dim: number?, keepdim: boolean?) -> Tensor
any(dim: number?, keepdim: boolean?) -> Tensor
where(condition: Tensor, y: Tensor) -> Tensor
index_select(dim: number, indices: Tensor) -> Tensor
gather(dim: number, index: Tensor) -> Tensor
scatter_(dim: number, index: Tensor, src: Tensor | number) -> Tensor
masked_fill(mask: Tensor, value: number) -> Tensor
masked_select(mask: Tensor) -> Tensor
isclose(other: Tensor, rtol: number?, atol: number?) -> Tensor
allclose(other: Tensor, rtol: number?, atol: number?) -> boolean
isnan() -> Tensor
isinf() -> Tensor
isfinite() -> Tensor
cdist(other: Tensor, p_norm: number?) -> Tensor
map(fn: UnaryOp) -> Tensor
map_(fn: UnaryOp) -> Tensor
map2(other: Tensor, fn: BinaryOp) -> Tensor
backward(opts: Tensor? | BackwardOptions?, legacyCachePath: boolean?) -> ()
backward_async(opts: Tensor? | BackwardOptions?, legacyCachePath: boolean?) -> PromiseType
zero_grad() -> ()
release_grad() -> boolean
requires_grad_(flag: boolean) -> Tensor
retain_grad() -> Tensor
set_config(config: TensorConfig) -> Tensor
get_config() -> TensorConfig
compile() -> Tensor
to_table() -> {number}
to_nested_table() -> NestedTable | number
_denseFlatView() -> Tensor
abs_() -> Tensor
acos() -> Tensor
acosh() -> Tensor
angle() -> Tensor
argsort(dim: number?, descending: boolean?) -> Tensor
as_strided(size: Shape, stride: Shape, storageOffset: number?) -> Tensor
asin() -> Tensor
asinh() -> Tensor
atan() -> Tensor
atan2(other: Tensor | number) -> Tensor
atanh() -> Tensor
bernoulli_(p: number?) -> Tensor
bfloat16() -> Tensor
bincount(minlength: number?, weights: Tensor?) -> Tensor
bool() -> Tensor
bucketize(boundaries: Tensor, right: boolean?) -> Tensor
byte() -> Tensor
cauchy_(median: number?, sigma: number?) -> Tensor
char() -> Tensor
clamp_(min: number?, max: number?) -> Tensor
conj() -> Tensor
copysign(other: Tensor | number) -> Tensor
cosh() -> Tensor
cummax(dim: number?) -> (Tensor, Tensor)
cummin(dim: number?) -> (Tensor, Tensor)
cumprod(dim: number) -> Tensor
deg2rad() -> Tensor
detach_() -> Tensor
diff(n: number?, dim: number?, prepend: Tensor?, append: Tensor?) -> Tensor
dim() -> number
double() -> Tensor
elemOffset() -> number
exp2() -> Tensor
exp_() -> Tensor
exponential_(lambd: number?) -> Tensor
flip(dims: {number}?) -> Tensor
fliplr() -> Tensor
flipud() -> Tensor
float() -> Tensor
fmod(other: Tensor | number) -> Tensor
geometric_(p: number?) -> Tensor
getByteSize() -> number
half() -> Tensor
heaviside(values: Tensor | number) -> Tensor
histc(bins: number?, min: number?, max: number?) -> Tensor
hypot(other: Tensor | number) -> Tensor
imag() -> Tensor
index_add(dim: number, index: Tensor, src: Tensor) -> Tensor
index_copy(dim: number, index: Tensor, source: Tensor) -> Tensor
index_fill(dim: number, index: Tensor, value: number) -> Tensor
index_put(indices: Tensor | {Tensor}, values: Tensor | number, accumulate: boolean?) -> Tensor
int() -> Tensor
is_leaf() -> boolean
kthvalue(k: number, dim: number?) -> (Tensor, Tensor)
ldexp(other: Tensor | number) -> Tensor
log_normal_(mean: number?, std: number?) -> Tensor
log_softmax(dim: number?) -> Tensor
logaddexp(other: Tensor | number) -> Tensor
logcumsumexp(dim: number?) -> Tensor
logsumexp(dim: number?, keepdim: boolean?) -> Tensor
long() -> Tensor
masked_fill_(mask: Tensor, value: number) -> Tensor
masked_scatter(mask: Tensor, source: Tensor) -> Tensor
median(dim: number?) -> (Tensor, Tensor)
mm(other: Tensor) -> Tensor
mode(dim: number?, keepdim: boolean?) -> (Tensor, Tensor)
nanargmax(dim: number?, keepdim: boolean?) -> Tensor
nanargmin(dim: number?, keepdim: boolean?) -> Tensor
nanmedian(dim: number?, keepdim: boolean?) -> (Tensor, Tensor?)
nanquantile(q: number | Tensor, dim: number?, keepdim: boolean?) -> Tensor
nanstd(dim: number?, unbiased: boolean?, keepdim: boolean?) -> Tensor
nanvar(dim: number?, unbiased: boolean?, keepdim: boolean?) -> Tensor
neg_() -> Tensor
nonzero(asTuple: boolean?) -> Tensor | {Tensor}
normal_(mean: number?, std: number?) -> Tensor
numBytes() -> number
pdist(p: number?) -> Tensor
pow_(exponent: number) -> Tensor
rad2deg() -> Tensor
random_(from: number?, to: number?) -> Tensor
real() -> Tensor
register_hook(hook: (Tensor) -> Tensor?) -> { remove: () -> () }
relu() -> Tensor
relu_() -> Tensor
remainder(other: Tensor | number) -> Tensor
repeat_interleave(repeats: Tensor | number | {number}, dim: number?) -> Tensor
rsqrt() -> Tensor
scatter(dim: number, index: Tensor, srcOrValue: Tensor | number, reduce: string?) -> Tensor
scatter_add(dim: number, index: Tensor, src: Tensor) -> Tensor
searchsorted(values: Tensor | number, opts: boolean | SearchSortedOptions?) -> Tensor
short() -> Tensor
sigmoid() -> Tensor
sigmoid_() -> Tensor
sinc() -> Tensor
sinh() -> Tensor
softmax(dim: number?) -> Tensor
sort(dim: number?, descending: boolean?) -> (Tensor, Tensor)
sqrt_() -> Tensor
squeeze_(dim: number?) -> Tensor
stride(dim: number?) -> number | {number}
take(index: Tensor) -> Tensor
take_along_dim(indices: Tensor, dim: number?) -> Tensor
tanh() -> Tensor
tanh_() -> Tensor
to(dtype: DType | string) -> Tensor
tolist() -> NestedTable | number
topk(k: number, dim: number?, largest: boolean?, sorted: boolean?) -> (Tensor, Tensor)
transpose_(dim0: number, dim1: number) -> Tensor
tril_(k: number?) -> Tensor
triu_(k: number?) -> Tensor
trunc() -> Tensor
type_as(other: Tensor) -> Tensor
unflatten(dim: number, sizes: number | Shape) -> Tensor
uniform_(from: number?, to: number?) -> Tensor
unique(sorted: boolean | UniqueOptions?, return_inverse: boolean?, return_counts: boolean?, dim: number?) -> (Tensor, Tensor?, Tensor?)
unique_consecutive(return_inverse: boolean?, return_counts: boolean?, dim: number?) -> (Tensor, Tensor?, Tensor?)
unsqueeze_(dim: number) -> Tensor
view_as_complex() -> ComplexTensor
to_buffer() -> buffer
toString(precision: number?) -> string
nbytes() -> number
logical_bytes() -> number
byteCount() -> number
getByteCount() -> number
byteSize() -> number
elementSize() -> number
debug() -> TensorDebugInfo
```

:::note[Tensor method notes]

- `size(dim?)` returns one dimension size when you pass `dim`. With no argument it returns `numel`, not the first dimension.
- `offset` is a byte offset into the shared storage. `elemOffset()` returns the element offset.
- `get` and `set_` use 1-based coordinates. Wide integer dtypes return or accept `UInt64Value`, `Int64Value`, `UInt128Value`, or `Int128Value`. `get`, `item`, and `to_table` fold wide integers into Lua numbers and raise when a value does not fit exactly.
- `to(dtype)` accepts a DType value or dtype name string. A float-to-integer cast truncates toward zero and saturates at the dtype limits.
- `topk`, `sort`, `kthvalue`, `median`, `mode`, and `nanmedian` return two values: values and indices (or values and index tensor). `pairwise_distance`-style helpers are not Tensor methods.
- `max` and `min` return values only. Use `argmax` and `argmin` for positions.
- `var` and `std` compute population variance (divide by `n`) in this build and ignore the `unbiased` argument. `nanvar` and `nanstd` use `n - 1` by default and accept a `{ correction = n }` table to change it.
- `mode` returns the largest value and its first position, not the most frequent value. Use `bincount` or `unique` to count values.
- `norm(p?, dim?, keepdim?)` computes `(sum(x^p))^(1/p)` and does not take absolute values first.
- `argsort` returns only indices. `map(fn, dfn?)` accepts an optional derivative callback.
- `repeat(...)` accepts one sizes table or several number arguments. It forwards to the same logic as the root `tile`. Use `repeat_tensor(repeats)` when you already have a shape table.
- `compile()` validates the tensor, marks it as compiled, and returns the same tensor. It raises on a destroyed or invalid tensor. Numeric results stay the same.
- `tanh_()` applies `tanh` in place and returns the same tensor.
- `round(ndigits?, mode?)` defaults to 0 digits and `Enums.RoundMode.HalfToEven`.
- `backward(opts?, legacyCachePath?)` accepts a gradient Tensor or `BackwardOptions`. The option keys are `grad`, `cachePath`, `retain_graph`/`retainGraph`, and `create_graph`/`createGraph`.
- `nbytes`, `byteCount`, `getByteCount`, `byteSize`, and `numBytes` return total storage bytes. `elementSize` and `getByteSize` return bytes per element. `logical_bytes` returns `numel * elementSize`.
- `copy_(source)` requires the same `numel` and dtype as `source`.
- `to_buffer` writes raw bytes in the tensor dtype. `from_buffer` reads Float64 values.
- `destroy` releases the storage reference. `detach` shares data and removes history. `clone` copies data. `detach_` clears graph fields in place.
- `x()` with no arguments returns the same independent copy as `x:clone()`. `x:t()` is the transpose method, not a copy. Calling a tensor with arguments or on a destroyed tensor raises an error.

:::

## `LewaTorch.NN`

### Namespaces

| Table | Contents |
| --- | --- |
| `NN.Activations` | 26 activations including `softmax` and `log_softmax`. See [Activations](./nn-activations.md). |
| `NN.Norm` | `layer_norm`, `rms_norm`, `group_norm`. The related `batch_norm`, `instance_norm`, `normalize`, and `local_response_norm` functions live in `NN.Functional` in this build. See [Normalization](./nn-normalization.md). |
| `NN.Losses` | Loss functions plus four aliases from `NN.Functional` (23 functions in all, including `pairwise_distance` and `cosine_similarity`). See [Losses](./nn-losses.md). |
| `NN.Functional` | 147 stateless operations plus aliases of Activations, Norm, and Losses. See the functional pages linked below. |
| `NN.Metrics` | 11 metric functions. See [Metrics and initializers](./nn-metrics-init.md). |
| `NN.Image` | `interpolate`, `recommendedMode`. See [Vision helpers](./nn-functional-vision.md). |
| `NN.Checkpoint` | `checkpoint`. See [Checkpointing, einsum, pruning, and SWA](./nn-module-utils.md). |
| `NN.Einsum` | `einsum`. See [Checkpointing, einsum, pruning, and SWA](./nn-module-utils.md). |
| `NN.init` | 15 initializer functions including `calculate_gain`. See [Metrics and initializers](./nn-metrics-init.md). |
| `NN.utils` | Pruning, parametrization, weight norm, spectral norm, and fusion helpers. See [Checkpointing, einsum, pruning, and SWA](./nn-module-utils.md). |
| `NN.swa_utils` | `AveragedModel`, `SWALR`, `update_bn`. See [Checkpointing, einsum, pruning, and SWA](./nn-module-utils.md). |
| `NN.Optimizers` | Core and extra optimizers, schedulers, LR helpers, and clipping. See [Optimizers](./optimizers.md). |

The guide pages for each table are [NN overview](./nn.md), [Activations](./nn-activations.md), [Normalization](./nn-normalization.md), [Losses](./nn-losses.md), [Convolution and pooling](./nn-functional-conv-pool.md), [Vision helpers](./nn-functional-vision.md), [Other functional operations](./nn-functional-other.md), [Metrics and initializers](./nn-metrics-init.md), and [Checkpointing, einsum, pruning, and SWA](./nn-module-utils.md).

### `NN.Functional` signatures (147)

This block is generated from `NN.Functional` documentation. Aliases of Activations, Norm, and Losses are included. Every function also accepts `FlowTensor` inputs. Each function has its own guide section on the functional pages: [convolution and pooling](./nn-functional-conv-pool.md), [vision helpers](./nn-functional-vision.md), and [other functional operations](./nn-functional-other.md), plus the activation, normalization, and loss pages.

```text
Functional.adaptive_avg_pool1d(input: Tensor, outputSize: number): Tensor
Functional.adaptive_avg_pool2d(input: Tensor, outputSize: {number}): Tensor
Functional.adaptive_avg_pool3d(input: Tensor, outputSize: {number}): Tensor
Functional.adaptive_max_pool1d(input: Tensor, outputSize: number): Tensor
Functional.adaptive_max_pool2d(input: Tensor, outputSize: {number}): Tensor
Functional.adaptive_max_pool3d(input: Tensor, outputSize: {number}): Tensor
Functional.addmm(input: Tensor, mat1: Tensor, mat2: Tensor, beta: number?, alpha: number?): Tensor
Functional.affine_grid(theta: Tensor, size: {number}, align_corners: boolean?) -> Tensor
Functional.alibi(attentionScores: Tensor, slopes: Tensor): Tensor
Functional.alpha_dropout(x: Tensor, p: number?, training: boolean?): Tensor
Functional.avg_pool1d(input: Tensor, kernelSize: number, stride: number?, padding: number?, ceilMode: boolean?, countIncludePad: boolean?): Tensor
Functional.avg_pool2d(input: Tensor, kernelSize: number | {number}, stride: number | {number}?, padding: number | {number}?, ceilMode: boolean?, countIncludePad: boolean?): Tensor
Functional.avg_pool3d(input: Tensor, kernelSize: number | {number}, stride: number | {number}?, padding: number | {number}?, ceilMode: boolean?, countIncludePad: boolean?): Tensor
-- avg_pool1d/2d/3d: countIncludePad defaults to true (divide by the full kernel area); pass false to divide each window by its in-bounds tap count.
Functional.batch_norm(input: Tensor, running_mean: Tensor?, running_var: Tensor?, weight: Tensor?, bias: Tensor?, training: boolean?, momentum: number?, eps: number?) -> Tensor
Functional.bernoulli(input: Tensor, rng: (() -> number)?): Tensor
Functional.bilinear(input1: Tensor, input2: Tensor, weight: Tensor, bias: Tensor?): Tensor
-- Functional-only: there is no Tensor:bilinear method; call Functional.bilinear or the root wrapper.
Functional.binary_cross_entropy(prediction: Tensor, target: Tensor): Tensor
Functional.binary_cross_entropy_with_logits(logits: Tensor, target: Tensor): Tensor
Functional.bmm(input: Tensor, other: Tensor): Tensor
Functional.cdist(x1: Tensor, x2: Tensor, p: number?): Tensor
Functional.celu(x: Tensor, alpha: number?): Tensor
Functional.circular_pad(input: Tensor, padding: {number}): Tensor
Functional.constant_pad(input: Tensor, padding: {number}, value: number): Tensor
Functional.conv1d(input: Tensor, weight: Tensor, bias: Tensor?, stride: number?, padding: number?, dilation: number?, groups: number?): Tensor
Functional.conv2d(input: Tensor, weight: Tensor, bias: Tensor?, stride: number | {number}?, padding: number | {number}?, dilation: number | {number}?, groups: number?): Tensor
Functional.conv3d(input: Tensor, weight: Tensor, bias: Tensor?, stride: number | {number}?, padding: number | {number}?, dilation: number | {number}?, groups: number?): Tensor
Functional.conv_transpose1d(input: Tensor, weight: Tensor, bias: Tensor?, stride: number?, padding: number?, outputPadding: number?, groups: number?, dilation: number?): Tensor
Functional.conv_transpose2d(input: Tensor, weight: Tensor, bias: Tensor?, stride: number | {number}?, padding: number | {number}?, outputPadding: number | {number}?, groups: number?, dilation: number | {number}?): Tensor
Functional.conv_transpose3d(input: Tensor, weight: Tensor, bias: Tensor?, stride: number | {number}?, padding: number | {number}?, outputPadding: number | {number}?, groups: number?, dilation: number | {number}?): Tensor
-- conv_transpose2d/3d backward is the span gather/correlation in Execution/ConvTransposeBackward; outputPadding=1 is pinned.
-- Execution.Operation.Register asserts on duplicate names; Operation.RegisteredNames() lists every registration in order. Ops/Convolution owns conv2d/conv3d/conv_transpose2d/conv_transpose3d.
-- Core.Tensor.Op.SpanIO (tasks 228/229) exports readAll, readNumbers, writeAll, makeAccessor, copyFlat and makeWriter shared by Op/ScatterAdd, Op/IndexAdd, Op/Bincount and Op/RepeatInterleave.
Functional.cosine_embedding_loss(x1: Tensor, x2: Tensor, target: Tensor, margin: number?): Tensor
Functional.cosine_similarity(x1: Tensor, x2: Tensor, dim: number?, eps: number?): Tensor
Functional.cross(input: Tensor, other: Tensor, dim: number?): Tensor
Functional.cross_entropy(input: Tensor, target: Tensor, opts: CrossEntropyOptions?): Tensor
Functional.ctc_loss(logProbabilities: Tensor, targets: Tensor, inputLengths: Tensor, targetLengths: Tensor, blank: number?, reduction: string?): Tensor
Functional.diag(input: Tensor, offset: number?): Tensor
Functional.diagonal(input: Tensor, offset: number?, dim1: number?, dim2: number?): Tensor
Functional.dot(input: Tensor, other: Tensor): Tensor
Functional.dropout(x: Tensor, p: number?, training: boolean?, rng: (() -> number)?): Tensor
Functional.dropout1d(input: Tensor, p: number?, training: boolean?, inplace: boolean?) -> Tensor
Functional.dropout2d(input: Tensor, p: number?, training: boolean?, inplace: boolean?) -> Tensor
Functional.dropout3d(input: Tensor, p: number?, training: boolean?, inplace: boolean?) -> Tensor
Functional.elu(x: Tensor, alpha: number?): Tensor
Functional.embedding(weight: Tensor, indices: Tensor): Tensor
Functional.embedding_bag(input: Tensor, weight: Tensor, offsets: Tensor?, max_norm: number?, norm_type: number?, scale_grad_by_freq: boolean?, mode: string?, sparse: boolean?, per_sample_weights: Tensor?, include_last_offset: boolean?) -> Tensor
Functional.feature_alpha_dropout(x: Tensor, p: number?, training: boolean?): Tensor
Functional.fold(input: Tensor, output_size: NumberOrTable, kernel_size: NumberOrTable, dilation: NumberOrTable?, padding: NumberOrTable?, stride: NumberOrTable?) -> Tensor
Functional.fractional_max_pool2d(input: Tensor, kernel_size: NumberOrTable, output_size: NumberOrTable?, output_ratio: NumberOrTable?, return_indices: boolean?) -> (Tensor, Tensor?)
Functional.fractional_max_pool3d(input: Tensor, kernel_size: NumberOrTable, output_size: NumberOrTable?, output_ratio: NumberOrTable?, return_indices: boolean?) -> (Tensor, Tensor?)
Functional.gaussian_nll_loss(input: Tensor, target: Tensor, variance: Tensor, full: boolean?, eps: number?): Tensor
Functional.geglu(x: Tensor, dim: number?): Tensor
Functional.gelu(x: Tensor): Tensor
Functional.gelu_exact(x: Tensor): Tensor
Functional.glu(x: Tensor, dim: number?): Tensor
Functional.grid_sample(input: Tensor, grid: Tensor, mode: string?, padding_mode: string?, align_corners: boolean?) -> Tensor
Functional.group_norm(x: Tensor, numGroups: number, weight: Tensor?, bias: Tensor?, eps: number?): Tensor
Functional.gumbel_softmax(logits: Tensor, tau: number?, hard: boolean?, dim: number?) -> Tensor
Functional.hadamard(input: Tensor, other: Tensor): Tensor
Functional.hardshrink(input: Tensor, lambd: number?) -> Tensor
Functional.hardsigmoid(x: Tensor): Tensor
Functional.hardswish(x: Tensor): Tensor
Functional.hardtanh(x: Tensor, minValue: number?, maxValue: number?): Tensor
Functional.hinge_embedding_loss(input: Tensor, target: Tensor, margin: number?): Tensor
Functional.huber_loss(prediction: Tensor, target: Tensor, delta: number?): Tensor
Functional.instance_norm(input: Tensor, running_mean: Tensor?, running_var: Tensor?, weight: Tensor?, bias: Tensor?, use_input_stats: boolean?, momentum: number?, eps: number?) -> Tensor
Functional.interpolate(input: Tensor, size: NumberOrTable?, scale_factor: NumberOrTable?, mode: string?, align_corners: boolean?, recompute_scale_factor: boolean?, antialias: boolean?) -> Tensor
Functional.kl_div(input: Tensor, target: Tensor): Tensor
Functional.kron(input: Tensor, other: Tensor): Tensor
Functional.l1_loss(prediction: Tensor, target: Tensor): Tensor
Functional.layer_norm(x: Tensor, normalizedShape: Shape, weight: Tensor?, bias: Tensor?, eps: number?): Tensor
Functional.leaky_relu(x: Tensor, negativeSlope: number?): Tensor
Functional.linear(x: Tensor, weight: Tensor, bias: Tensor?): Tensor
Functional.local_response_norm(input: Tensor, size: number, alpha: number?, beta: number?, k: number?) -> Tensor
Functional.log_softmax(x: Tensor, dim: number?): Tensor
Functional.logsigmoid(x: Tensor): Tensor
Functional.logsumexp(x: Tensor, dim: number?, keepDim: boolean?): Tensor
Functional.lp_pool1d(input: Tensor, norm_type: number, kernel_size: NumberOrTable, stride: NumberOrTable?, ceil_mode: boolean?) -> Tensor
Functional.lp_pool2d(input: Tensor, norm_type: number, kernel_size: NumberOrTable, stride: NumberOrTable?, ceil_mode: boolean?) -> Tensor
Functional.lp_pool3d(input: Tensor, norm_type: number, kernel_size: NumberOrTable, stride: NumberOrTable?, ceil_mode: boolean?) -> Tensor
Functional.margin_ranking_loss(input1: Tensor, input2: Tensor, target: Tensor, margin: number?): Tensor
Functional.matmul(input: Tensor, other: Tensor): Tensor
Functional.max_pool1d(input: Tensor, kernelSize: number, stride: number?, padding: number?, dilation: number?, ceilMode: boolean?): Tensor
Functional.max_pool2d(input: Tensor, kernelSize: number | {number}, stride: number | {number}?, padding: number | {number}?, dilation: number | {number}?, ceilMode: boolean?): Tensor
Functional.max_pool3d(input: Tensor, kernelSize: number | {number}, stride: number | {number}?, padding: number | {number}?, dilation: number | {number}?, ceilMode: boolean?): Tensor
Functional.max_unpool1d(input: Tensor, indices: Tensor, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, output_size: NumberOrTable?) -> Tensor
Functional.max_unpool2d(input: Tensor, indices: Tensor, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, output_size: NumberOrTable?) -> Tensor
Functional.max_unpool3d(input: Tensor, indices: Tensor, kernel_size: NumberOrTable, stride: NumberOrTable?, padding: NumberOrTable?, output_size: NumberOrTable?) -> Tensor
Functional.mish(x: Tensor): Tensor
Functional.mm(input: Tensor, other: Tensor): Tensor
Functional.mse_loss(prediction: Tensor, target: Tensor): Tensor
Functional.multi_head_attention(query: Tensor, key: Tensor, value: Tensor, numHeads: number, inProjectionWeight: Tensor?, inProjectionBias: Tensor?, outProjectionWeight: Tensor?, outProjectionBias: Tensor?, dropout: number?, training: boolean?): Tensor
Functional.multi_label_margin_loss(input: Tensor, target: Tensor, reduction: Reduction?) -> Tensor
Functional.multi_margin_loss(input: Tensor, target: Tensor, p: number?, margin: number?, weight: Tensor?, reduction: Reduction?) -> Tensor
Functional.multinomial(input: Tensor, numSamples: number, replacement: boolean?, rng: (() -> number)?): Tensor
Functional.mv(input: Tensor, vector: Tensor): Tensor
Functional.nll_loss(input: Tensor, target: Tensor, opts: { reduction: string? }?): Tensor  -- reduction = "mean" (default) | "sum" | "none"
Functional.normal(input: Tensor, mean: number?, std: number?, rng: (() -> number)?): Tensor
Functional.normalize(input: Tensor, p: number?, dim: number?, eps: number?) -> Tensor
Functional.one_hot(indices: Tensor, numClasses: number): Tensor
Functional.outer(input: Tensor, other: Tensor): Tensor
Functional.pack_padded_sequence(input: Tensor, lengths: Tensor, batchFirst: boolean?, enforceSorted: boolean?): Tensor
Functional.pad(input: Tensor, padding: {number}, mode: string?, value: number?): Tensor
-- pad: mode "constant" is differentiable (built from narrow/cat borders); replicate/reflect/circular raise on a grad-tracking input.
Functional.pad_packed_sequence(input: Tensor, batchFirst: boolean?, paddingValue: number?): Tensor
Functional.pad_sequence(sequences: {Tensor}, batchFirst: boolean?, paddingValue: number?): Tensor
Functional.pairwise_distance(x1: Tensor, x2: Tensor, p: number?, eps: number?): Tensor
Functional.pdist(x: Tensor, p: number?): Tensor
Functional.pixel_shuffle(input: Tensor, upscale_factor: number) -> Tensor
Functional.pixel_unshuffle(input: Tensor, downscale_factor: number) -> Tensor
Functional.poisson_nll_loss(input: Tensor, target: Tensor, logInput: boolean?, full: boolean?, eps: number?): Tensor
Functional.prelu(x: Tensor, weight: Tensor): Tensor
Functional.reflection_pad(input: Tensor, padding: {number}): Tensor
Functional.reglu(x: Tensor, dim: number?): Tensor
Functional.relu(x: Tensor): Tensor
Functional.relu6(x: Tensor): Tensor
Functional.replication_pad(input: Tensor, padding: {number}): Tensor
Functional.rms_norm(x: Tensor, normalizedShape: Shape, weight: Tensor?, eps: number?): Tensor
Functional.rope(x: Tensor, sin: Tensor, cos: Tensor, dim: number?): Tensor
Functional.rotary_embedding(x: Tensor, sin: Tensor, cos: Tensor, dim: number?): Tensor
Functional.rrelu(x: Tensor, lower: number?, upper: number?, training: boolean?): Tensor
Functional.scaled_dot_product_attention(query: Tensor, key: Tensor, value: Tensor, attnMask: Tensor?, dropoutP: number?, isCausal: boolean?): Tensor
Functional.selu(x: Tensor): Tensor
Functional.sigmoid(x: Tensor): Tensor
Functional.silu(x: Tensor): Tensor
Functional.smooth_l1_loss(prediction: Tensor, target: Tensor, beta: number?): Tensor
Functional.soft_margin_loss(input: Tensor, target: Tensor, reduction: Reduction?) -> Tensor
Functional.softmax(x: Tensor, dim: number?): Tensor
Functional.softmin(input: Tensor, dim: number?) -> Tensor
Functional.softplus(x: Tensor, beta: number?, threshold: number?): Tensor
Functional.softshrink(input: Tensor, lambd: number?) -> Tensor
Functional.softsign(x: Tensor): Tensor
Functional.swiglu(x: Tensor, dim: number?): Tensor
Functional.tanh(x: Tensor): Tensor
Functional.tanhshrink(input: Tensor) -> Tensor
Functional.threshold(input: Tensor, threshold: number, value: number) -> Tensor
Functional.trace(input: Tensor): Tensor
Functional.tril(input: Tensor, diagonal: number?): Tensor
Functional.triplet_margin_loss(anchor: Tensor, positive: Tensor, negative: Tensor, margin: number?, p: number?): Tensor
Functional.triplet_margin_with_distance_loss(anchor: Tensor, positive: Tensor, negative: Tensor, distance_function: ((Tensor, Tensor) -> Tensor)?, margin: number?, swap: boolean?, reduction: Reduction?) -> Tensor
Functional.triu(input: Tensor, diagonal: number?): Tensor
Functional.unfold(input: Tensor, kernel_size: NumberOrTable, dilation: NumberOrTable?, padding: NumberOrTable?, stride: NumberOrTable?) -> Tensor
Functional.uniform(input: Tensor, from: number?, to: number?, rng: (() -> number)?): Tensor
Functional.upsample_bilinear2d(input: Tensor, output_size: NumberOrTable?, align_corners: boolean?, scales: NumberOrTable?) -> Tensor
Functional.upsample_linear1d(input: Tensor, output_size: NumberOrTable?, align_corners: boolean?, scales: NumberOrTable?) -> Tensor
Functional.upsample_nearest1d(input: Tensor, output_size: NumberOrTable?, scales: NumberOrTable?) -> Tensor
Functional.upsample_nearest2d(input: Tensor, output_size: NumberOrTable?, scales: NumberOrTable?) -> Tensor
Functional.upsample_nearest3d(input: Tensor, output_size: NumberOrTable?, scales: NumberOrTable?) -> Tensor
Functional.upsample_trilinear3d(input: Tensor, output_size: NumberOrTable?, align_corners: boolean?, scales: NumberOrTable?) -> Tensor
Functional.vdot(input: Tensor, other: Tensor): Tensor
```

### `NN.Metrics`

`perplexity`, `accuracy`, `topk_accuracy`, `binary_accuracy`, `confusion_matrix`, `precision_recall_f1`, `mean_squared_error`, `mean_absolute_error`, `histogram`, `quantiles`, `sparsity`.

### `NN.init`

`calculate_gain`, `uniform_`, `normal_`, `constant_`, `ones_`, `zeros_`, `eye_`, `dirac_`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `orthogonal_`, `sparse_`, `trunc_normal_`.

### `NN.utils`

`prune`, `parametrize`, `weight_norm`, `remove_weight_norm`, `spectral_norm`, `remove_spectral_norm`, `fuse_modules`, `fuse_conv_bn_eval`.

### `NN.Optimizers`

```text
Optimizers.SGD(params, opts?) -> Optimizer
Optimizers.Adam(params, opts?) -> Optimizer
Optimizers.AdamW(params, opts?) -> Optimizer
Optimizers.RMSprop(params, opts?) -> Optimizer
Optimizers.Adagrad(params, opts?) -> Optimizer
Optimizers.Adadelta(params, opts?) -> Optimizer
Optimizers.Adamax(params, opts?) -> Optimizer
Optimizers.ASGD(params, opts?) -> Optimizer
Optimizers.LBFGS(params, opts?) -> Optimizer
Optimizers.Rprop(params, opts?) -> Optimizer
Optimizers.NAdam(params, opts?) -> Optimizer
Optimizers.RAdam(params, opts?) -> Optimizer
Optimizers.SparseAdam(params, opts?) -> Optimizer
Optimizers.StepLR(opt, opts?) -> Scheduler
Optimizers.ExponentialLR(opt, opts?) -> Scheduler
Optimizers.CosineAnnealingLR(opt, opts?) -> Scheduler
Optimizers.ReduceLROnPlateau(opt, opts?) -> Scheduler
Optimizers.WarmupCosineLR(opt, opts?) -> Scheduler
Optimizers.LinearWarmup(opt, opts?) -> Scheduler
Optimizers.MultiStepLR(opt, opts?) -> Scheduler
Optimizers.OneCycleLR(opt, opts?) -> Scheduler
Optimizers.CosineAnnealingWarmRestarts(opt, opts?) -> Scheduler
Optimizers.LambdaLR(opt, lr_lambda) -> Scheduler
Optimizers.MultiplicativeLR(opt, lr_lambda) -> Scheduler
Optimizers.ConstantLR(opt, opts?) -> Scheduler
Optimizers.LinearLR(opt, opts?) -> Scheduler
Optimizers.SequentialLR(opt, schedulers, milestones) -> Scheduler
Optimizers.ChainedScheduler(schedulers) -> Scheduler
Optimizers.CyclicLR(opt, opts?) -> Scheduler
Optimizers.LRScheduler(opt, lastEpoch?) -> Scheduler
Optimizers.PolynomialLR(opt, totalIters, power?, lastEpoch?) -> Scheduler
Optimizers.warmupCosineLR(step, baseLR, warmup, total, minLR?) -> number
Optimizers.stepDecayLR(step, baseLR, stepSize, gamma, minLR?) -> number
Optimizers.clip_grad_norm_(params, maxNorm, normType?) -> number
Optimizers.clip_grad_value_(params, clipValue) -> ()
Optimizers.lr_scheduler                                  -- table of LR scheduler constructors
```

## Module classes

`LewaTorch.Modules` contains these classes. See [Modules](./modules.md) for the base class, containers, state dicts, and hooks, [Core layers](./modules-layers.md) for `Linear`, `Embedding`, activation, dropout, and normalization modules, and [Convolution and sequence layers](./modules-conv-sequence.md) for convolution, pooling, padding, recurrent, attention, transformer, and lazy layers. [Losses](./nn-losses.md) covers each loss module.

- Core: `Module`, `Linear`, `Sequential`, `Embedding`, `ReLU`, `Gelu`, `Sigmoid`, `Tanh`, `SiLU`, `LeakyReLU`, `ELU`, `Softplus`, `Dropout`, `LayerNorm`, `RMSNorm`, `Softmax`, `Linear3d`, `MultiheadAttention`, `TransformerEncoderLayer`, `GPTBlock`, `Conv2d`, `LSTM`.
- Containers: `Parameter`, `Identity`, `Flatten`, `Unflatten`, `ModuleList`, `ModuleDict`, `ParameterList`, `ParameterDict`.
- Convolution, pooling, norm: `Conv1d`, `Conv3d`, `ConvTranspose2d`, `MaxPool1d`, `MaxPool2d`, `MaxPool3d`, `AvgPool1d`, `AvgPool2d`, `AvgPool3d`, `AdaptiveAvgPool1d`, `AdaptiveAvgPool2d`, `AdaptiveAvgPool3d`, `MaxUnpool1d`, `MaxUnpool2d`, `MaxUnpool3d`, `LPPool1d`, `LPPool2d`, `LPPool3d`, `FractionalMaxPool2d`, `FractionalMaxPool3d`, `BatchNorm1d`, `BatchNorm2d`, `BatchNorm3d`, `SyncBatchNorm`, `GroupNorm`, `InstanceNorm1d`, `InstanceNorm2d`, `InstanceNorm3d`, `LocalResponseNorm`.
- Resampling and rearrangement: `PixelShuffle`, `PixelUnshuffle`, `Unfold`, `Fold`, `UpsamplingNearest2d`, `UpsamplingBilinear2d`, `Upsample`.
- Activations and gating: `PReLU`, `RReLU`, `CELU`, `SELU`, `Hardtanh`, `Hardsigmoid`, `Hardswish`, `Mish`, `Softsign`, `LogSigmoid`, `GLU`, `LogSoftmax`, `Softmin`, `Threshold`, `Hardshrink`, `Softshrink`, `Tanhshrink`, `ReLU6`, `Softmax2d`, `Dropout1d`, `Dropout2d`, `Dropout3d`.
- Padding: `ZeroPad1d`, `ZeroPad2d`, `ZeroPad3d`, `ConstantPad1d`, `ConstantPad2d`, `ConstantPad3d`, `ReflectionPad1d`, `ReflectionPad2d`, `ReflectionPad3d`, `ReplicationPad1d`, `ReplicationPad2d`, `ReplicationPad3d`, `CircularPad1d`, `CircularPad2d`, `CircularPad3d`.
- Sequence and attention: `RNN`, `GRU`, `RNNCell`, `LSTMCell`, `GRUCell`, `TransformerEncoder`, `TransformerDecoder`, `TransformerEncoderLayer`, `TransformerDecoderLayer`, `CrossAttention`, `EmbeddingBag`, `Bilinear`.
- Lazy layers: `LazyLinear`, `LazyConv1d`, `LazyConv2d`, `LazyConv3d`.
- Loss modules: `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `CrossEntropyLoss`, `NLLLoss`, `KLDivLoss`, `PoissonNLLLoss`, `GaussianNLLLoss`, `CTCLoss`, `MarginRankingLoss`, `HingeEmbeddingLoss`, `TripletMarginLoss`, `CosineEmbeddingLoss`, `MultiMarginLoss`, `MultiLabelMarginLoss`, `SoftMarginLoss`, `BCEWithLogitsLoss`, `BCELoss`, `MultiLabelSoftMarginLoss`.

### Base `Module` methods

`Module.new`, `Module.Extend`, `Module.BeginSkipInit`, `Module.EndSkipInit`, `Module.ValidateRng`, `register_parameter`, `register_buffer`, `register_module`, `parameters`, `named_parameters`, `buffers`, `named_buffers`, `children`, `named_children`, `modules`, `named_modules`, `get_submodule`, `get_parameter`, `get_buffer`, `apply`, `train`, `eval`, `is_training`, `set_dtype`, `to`, `float`, `double`, `half`, `bfloat16`, `int`, `long`, `bool`, `requires_grad_`, `share_memory`, `zero_grad`, `state_dict`, `state_names`, `load_state_dict`, `register_forward_pre_hook`, `register_forward_hook`, `register_full_backward_hook`, `register_state_dict_hook`, `forward`, `__call`.

## Models and data

See [Models](./models.md) for each model method and example, and [Data](./data.md) for datasets, loaders, samplers, and collate helpers.

### `Models`

| Member | Signature |
| --- | --- |
| `ByteTokenizer` | `VocabSize = 256`, `MaskId = 257`, `Encode(text) -> Tensor`, `Decode(tokens) -> string` |
| `Language.Bert` | `new(vocab_size, block_size, n_layer, n_head, n_embd, dropout?, useBias?)`; `forward(idx, targets?)`; `evaluate(idx, targets)`; `eval_epoch(loader)` |
| `Language.LstmLm` | `new(vocab_size, n_embd, n_hidden, n_layer?, dropout?)`; `forward(idx, targets?)`; `generate(idx, maxNew, opts?)`; `greedyTokens(idx, maxNew)` |
| `Language.NanoGPT` | `new(vocab_size, block_size, n_layer, n_head, n_embd, dropout?, useBias?, checkpointEvery?, rng?)`; `forward(idx, targets?, cache?)`; `generate(idx, maxNew, opts?)`; `greedyTokens(idx, maxNew)`; `newKVCache(batch?, maxBytes?, opts?)`; `resetKVCache(cache)`; `fingerprint(perTensor?)`; `training_scheduler(optimizer, totalSteps)`; `train_step(idx, targets, optimizer, scheduler)`; `evaluate(idx, targets)`; `eval_epoch(loader)` |
| `Vision.ConvAutoencoder` | `new(in_chans, img_size, width1?, width2?)`; `forward(input) -> { recon, loss }` |
| `Vision.SimpleCNN` | `new(in_chans, img_size, num_classes, hidden?)`; `forward(input) -> Tensor` |
| `Vision.ViT` | `new(img_size, patch_size, in_chans, num_classes, embed_dim, depth, nhead, mlp_dim?, dropout?)`; `forward(input) -> Tensor` |
| `Zoo` | `Sizes`, `Kinds()`, `Get(kind, size)`, `PackName(kind, size)`, `AllNames()`, `ParamCount(kind, cfg)` |
| `Pretrained` | `HashStateDict`, `HashOf`, `Verify`, `SaveSpec`, `Load`, `Spec`, `List`, `Register`, `Unregister`, `SetPretrainedFolder`, `Clear` |

### `Data`

See [Data](./data.md) for each callable and example.

| Member | Signature |
| --- | --- |
| `TensorDataset` | `new(inputs, targets?)`, `:len()`, `:batchRows(pos)` |
| `Subset` | `new(dataset, indices)`, `:len()`, `:batchRows(pos)`, `Subset.Split(dataset, fracs, seed?)` |
| `DataLoader` | `new(dataset, batch_size?, opts?)`, `:num_batches()`, `:batches()` |
| `Synthetic` | `Blobs(n, dim?, classes?, std?, seed?)`, `NextToken(n, vocab, seqLen, seed?)`, `QuadImages(n, imgSize?, seed?)` |
| `Data` helpers | `random_split(dataset, lengths, seed?)`, `default_collate(batch)`, `ConcatDataset`, `IterableDataset`, `Dataset`, `Sampler`, `SequentialSampler`, `RandomSampler`, `SubsetRandomSampler`, `WeightedRandomSampler`, `BatchSampler` |

## Flow reference

See [Flow Tensors](./flow.md) for the custom-element guide, config fields, and method examples.

### Registry and constructors

```text
Flow.New(name: string, config: FlowConfig<T>) -> FlowInstance<T>
Flow.Get(name: string) -> FlowInstance?
Flow.Exists(name: string) -> boolean
Flow.Destroy(name: string) -> ()
Flow.List() -> {string}

flow:zeros(shape, requires_grad?) -> FlowTensor<T>
flow:ones(shape, requires_grad?) -> FlowTensor<T>
flow:full(shape, value, requires_grad?) -> FlowTensor<T>
flow:wrap(elements, shape) -> FlowTensor<T>
flow:tensor(t: Tensor) -> FlowTensor<T>
flow:new(data, shape?, requires_grad?) -> FlowTensor<T>
flow:resolveOp(opName, a, b?) -> T | FlowTensor<T>
```

### FlowTensor fields and methods

Fields: `shape`, `strides`, `numel`, `ndim`, `dtype`, `device`, `offset`, `requires_grad`, `grad`, `elements`, `tensor`, `parents`, `_op`, `_kind`.

The 120 declared `FlowTensor<T>` methods are listed below. For the 24 delegated methods, the 12 denied methods, and runtime notes, see [Tensor method fallback](./flow.md#tensor-method-fallback).

```text
flowtensor:abs(): FlowTensor<T>
flowtensor:add(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:add_(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:addmm(mat1: FlowTensor<T> | Tensor, mat2: FlowTensor<T> | Tensor, alpha: number?, beta: number?): FlowTensor<T>
flowtensor:all(): FlowTensor<T>
flowtensor:allclose(other: FlowTensor<T> | Tensor, rtol: number?, atol: number?): boolean
flowtensor:any(): FlowTensor<T>  -- OR reduction; true when any element is truthy
flowtensor:argmax(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
flowtensor:argmin(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
flowtensor:at(index: number): T
flowtensor:backward(): ()
flowtensor:bmm(other: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:byteCount(): number
flowtensor:byteSize(): number
flowtensor:cat(others: {FlowTensor<T> | Tensor}, dim: number): FlowTensor<T>
flowtensor:cdist(other: FlowTensor<T> | Tensor, p_norm: number?): FlowTensor<T>
flowtensor:ceil(): FlowTensor<T>
flowtensor:chunk(chunks: number, dim: number): {FlowTensor<T>}
flowtensor:clamp(lo: number, hi: number): FlowTensor<T>
flowtensor:clone(): FlowTensor<T>
flowtensor:contiguous(): FlowTensor<T>
flowtensor:copy_(src: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:cos(): FlowTensor<T>
flowtensor:cross(other: FlowTensor<T> | Tensor, dim: number?): FlowTensor<T>
flowtensor:cumsum(dim: number?): FlowTensor<T>
flowtensor:detach(): FlowTensor<T>
flowtensor:diag(offset: number?): FlowTensor<T>
flowtensor:div(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:div_(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:dot(other: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:elementSize(): number
flowtensor:eq(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:exp(): FlowTensor<T>
flowtensor:expand(shape: Shape): FlowTensor<T>
flowtensor:fill_(value: T | number): FlowTensor<T>
flowtensor:flatten(startDim: number?, endDim: number?): FlowTensor<T>
flowtensor:floor(): FlowTensor<T>
flowtensor:frobenius(): FlowTensor<T>
flowtensor:gather(dim: number, index: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:ge(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:get(indices: Indices): T
flowtensor:getByteCount(): number
flowtensor:gt(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:hadamard(other: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:index_select(dim: number, indices: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:is_contiguous(): boolean
flowtensor:is_same_shape(other: FlowTensor<T>): boolean
flowtensor:isclose(other: FlowTensor<T> | Tensor, rtol: number?, atol: number?): FlowTensor<T>
flowtensor:isfinite(): FlowTensor<T>
flowtensor:isinf(): FlowTensor<T>
flowtensor:isnan(): FlowTensor<T>
flowtensor:item(): T
flowtensor:kron(other: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:le(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:log(): FlowTensor<T>
flowtensor:logical_bytes(): number
flowtensor:logsumexp(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
flowtensor:lt(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:map(fn: UnaryOp): FlowTensor<T>
flowtensor:map2(other: FlowTensor<T> | Tensor, fn: BinaryOp): FlowTensor<T>
flowtensor:masked_fill(mask: FlowTensor<T> | Tensor, value: number): FlowTensor<T>
flowtensor:masked_select(mask: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:matmul(other: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:max(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
flowtensor:mean(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
flowtensor:min(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
flowtensor:mul(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:mul_(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:mv(vec: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:narrow(dim: number, start: number, length: number): FlowTensor<T>
flowtensor:nbytes(): number
flowtensor:ne(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:neg(): FlowTensor<T>
flowtensor:norm(): FlowTensor<T>
flowtensor:op(name: string, ...: T): FlowTensor<T>
flowtensor:outer(other: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:permute(order: Indices): FlowTensor<T>
flowtensor:pow(exponent: number): FlowTensor<T>
flowtensor:prod(dim: number?, keepdim: boolean?): FlowTensor<T>
flowtensor:reciprocal(): FlowTensor<T>
flowtensor:relu(): FlowTensor<T>
flowtensor:repeat_tensor(repeats: Indices): FlowTensor<T>
flowtensor:requires_grad_(flag: boolean): FlowTensor<T>
flowtensor:reshape(shape: Shape): FlowTensor<T>
flowtensor:retain_grad(): FlowTensor<T>
flowtensor:round(): FlowTensor<T>
flowtensor:select(dim: number, index: number): FlowTensor<T>
flowtensor:set_(indices: Indices, value: T | number): ()
flowtensor:shape_of(): Shape
flowtensor:sigmoid(): FlowTensor<T>
flowtensor:sign(): FlowTensor<T>
flowtensor:sin(): FlowTensor<T>
flowtensor:size(dim: number?): number
flowtensor:softmax(dim: number | {number}?): FlowTensor<T>
flowtensor:split(size: number, dim: number): {FlowTensor<T>}
flowtensor:sqrt(): FlowTensor<T>
flowtensor:square(): FlowTensor<T>
flowtensor:squeeze(dim: number?): FlowTensor<T>
flowtensor:stack(others: {FlowTensor<T> | Tensor}, dim: number): FlowTensor<T>
flowtensor:std(dim: number | {number}?, keepdim: boolean?, unbiased: boolean?): FlowTensor<T>
flowtensor:sub(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:sub_(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
flowtensor:sum(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
flowtensor:sum_expr(dim: Indices?, fn: (ctx: SumContext) -> number): FlowTensor<T>
flowtensor:t(): FlowTensor<T>
flowtensor:tanh(): FlowTensor<T>
flowtensor:toString(precision: number?): string
flowtensor:to_buffer(): buffer
flowtensor:to_table(): {number}
flowtensor:to_tensor(): Tensor
flowtensor:trace(): FlowTensor<T>
flowtensor:transpose(dim0: number, dim1: number): FlowTensor<T>
flowtensor:tril(k: number?): FlowTensor<T>
flowtensor:triu(k: number?): FlowTensor<T>
flowtensor:unsqueeze(dim: number): FlowTensor<T>
flowtensor:var(dim: number | {number}?, keepdim: boolean?, unbiased: boolean?): FlowTensor<T>
flowtensor:view(shape: Shape): FlowTensor<T>
flowtensor:where(condition: FlowTensor<T> | Tensor, y: FlowTensor<T> | Tensor): FlowTensor<T>
flowtensor:zero_(): FlowTensor<T>
flowtensor:zero_grad(): ()
```

## I/O and diagnostics

See [I/O and Serialization](./io.md) for `save`, `load`, buffers, and GGUF examples, and [Diagnostics and Extending](./tools.md) for testing, benchmarks, diagnostics, custom kernels, and compiled graphs.

### IO

```text
IO.GGUF.Export(entries: {IOEntry}, config?: GGUFExportConfig) -> string
IO.GGUF.Import(blob: string) -> IOImport
IO.ONNX.Export(entries, config?) -> string        -- raises "not implemented yet"
IO.ONNX.Import(blob: string) -> IOImport          -- raises "not implemented yet"
```

### Utils

```text
Utils.Debug.Benchmark.TimeIt(iters, fn, warmup?) -> BenchmarkStats
Utils.Debug.Benchmark.Compare(aName, fnA, bName, fnB, iters?) -> BenchmarkComparison

Utils.Memory.BitRange.Get(dtype) -> BitRangeResult
Utils.Memory.BitRange.ListAll() -> {[DType]: BitRangeResult}
Utils.Memory.BitRange.ListAllSorted() -> {...}
Utils.Memory.BitRange.Min(dtype) -> number
Utils.Memory.BitRange.Max(dtype) -> number
Utils.Memory.BitRange.Bits(dtype) -> number
Utils.Memory.BitRange.IsSigned(dtype) -> boolean
Utils.Memory.BitRange.IsFloat(dtype) -> boolean
Utils.Memory.BitRange.IsInteger(dtype) -> boolean
Utils.Memory.BitRange.IsBoolean(dtype) -> boolean
Utils.Memory.BitRange.Clamp(value, dtype) -> number
Utils.Memory.BitRange.CanRepresent(value, dtype) -> boolean

Utils.Memory.SizeString.Format(bytes, decimals?) -> string
Utils.Memory.SizeString.Tensor(tensor, decimals?) -> string
Utils.Memory.SizeString.ShapeAndSize(tensor, decimals?) -> string
Utils.Memory.SizeString.ByElements(numel, byteSize, decimals?) -> string

Utils.Parallel.SuggestWorkers.Suggest(numel, opts?) -> number
```

### Diagnostics and debug

```text
Diagnostics.Metrics                        -- same table as NN.Metrics
Diagnostics.Timing.compare(label, fnA, fnB, opts?) -> TimingResult
Diagnostics.Timing.judge(aFirst, bFirst, aSecond, bSecond, tol?) -> TimingJudgement
Diagnostics.Timing.format(result) -> string

Diagnostics.watch(name, tensor, opts?) -> WatchRecord
Diagnostics.records(name?) -> Records
Diagnostics.summary(label?) -> string
Diagnostics.reset() -> ()
Diagnostics.Watch.step() -> ()
Diagnostics.Watch.stats() -> { names, steps, current, histCells }
Diagnostics.Watch.setPrinter(fn?) -> ()

debug.trimMemory() -> { beforeKB, afterKB, droppedKernels, droppedTensors, droppedPlans, droppedCapture, droppedProfiles, droppedCompiled, droppedWorkers, droppedChecks }
debug.resetStats() -> {[string]: boolean}
debug.memoryReport() -> { gcinfoKB, gemmStats?, liveTensors? }
debug.STAT_KEYS -> {string}
```

## Namespace index

Each namespace has its own beginner guide page with one section per function. The lists below are the quick lookup.

### `special`

`erf`, `erfc`, `erfinv`, `lgamma`, `gammaln`, `digamma`, `psi`, `polygamma`, `i0`, `i1`, `sinc`, `logit`, `expit`, `xlogy`, `xlog1py`, `entr`, `ndtr`, `ndtri`, `softplus`, `erfcx`, `log_ndtr`, `zeta`, `log1p`, `expm1`, `bessel_j0`, `bessel_j1`, `bessel_y0`, `bessel_y1`, `modified_bessel_i0`, `modified_bessel_i1`, `modified_bessel_k0`, `modified_bessel_k1`, `scaled_modified_bessel_k0`, `scaled_modified_bessel_k1`, `spherical_bessel_j0`, `airy_ai`, `i0e`, `i1e`, `gammainc`, `gammaincc`, `gammaincinv`, `gammainccinv`, `betainc`, `multigammaln`. See [Special functions](./namespaces-special.md).

### `fft` and `signal`

`fft.fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `rfft`, `irfft`, `rfft2`, `irfft2`, `rfftn`, `irfftn`, `hfft`, `ihfft`, `hfft2`, `ihfft2`, `hfftn`, `ihfftn`, `fftshift`, `ifftshift`, `fftfreq`, `rfftfreq`, `isComplex`.

`signal.hann_window`, `hamming_window`, `blackman_window`, `bartlett_window`, `kaiser_window`, `cosine_window`, `exponential_window`, `gaussian_window`, `general_cosine_window`, `general_hamming_window`, `lanczos_window`, `nuttall_window`, `stft`, `istft`; `signal.windows.hann`, `hamming`, `blackman`, `bartlett`, `kaiser`, `cosine`, `exponential`, `gaussian`, `general_cosine`, `general_hamming`, `lanczos`, `nuttall`. See [FFT and signal](./namespaces-fft-signal.md).

### `linalg`

`det`, `slogdet`, `logdet`, `inverse`, `inv`, `pinv`, `cholesky`, `cholesky_ex`, `cholesky_inverse`, `cholesky_solve`, `lu`, `lu_factor`, `lu_factor_ex`, `lu_solve`, `lu_unpack`, `ldl_factor`, `ldl_factor_ex`, `ldl_solve`, `qr`, `householder_product`, `svd`, `svdvals`, `eigh`, `eigvalsh`, `eig`, `eigvals`, `solve`, `solve_ex`, `triangular_solve`, `pinverse`, `lstsq`, `matrix_rank`, `matrix_power`, `matrix_exp`, `cond`, `vector_norm`, `matrix_norm`, `norm`, `tensordot`, `inner`, `ger`, `vecdot`, `cross`, `multi_dot`, `chain_matmul`, `addr`, `addbmm`, `baddbmm`, `addcmul`, `addcdiv`, `addmv`, `vander`, `cov`, `corrcoef`, `nuclear_norm`, `diag`, `diag_embed`, `diagonal`, `trace`, `tensorinv`, `tensorsolve`, `inv_ex`. See [Linear algebra namespace](./namespaces-linalg.md).

### `random`

`manual_seed`, `seed`, `initial_seed`, `get_rng_state`, `set_rng_state`, `rand`, `randn`, `randint`, `randperm`, `bernoulli`, `multinomial`, `normal`, `uniform`, `exponential`, `cauchy`, `geometric`, `log_normal`, `random_`, `rand_like`, `randn_like`, `randint_like`. See [Random numbers](./namespaces-random.md).

### `distributions`

`Distribution`, `Normal`, `Uniform`, `Bernoulli`, `Categorical`, `Exponential`, `Beta`, `Gamma`, `Laplace`, `Cauchy`, `Chi2`, `StudentT`, `Poisson`, `Multinomial`, `MultivariateNormal`, `Dirichlet`, `Independent`.

Methods: `sample`, `rsample`, `log_prob`, `entropy`, `cdf`, `mean`, `variance`, `stddev`, `batch_shape`, `event_shape`. See [Distributions, constraints, and transforms](./namespaces-distributions.md).

### `constraints`

`boolean`, `real`, `positive`, `nonnegative`, `unit_interval`, `simplex`, `symmetric`, `lower_cholesky`, `greater_than`, `interval`, `independent`.

### `transforms`

`IdentityTransform`, `ExpTransform`, `SigmoidTransform`, `TanhTransform`, `SoftplusTransform`, `AffineTransform`, `ComposeTransform`. Methods: `forward`, `inverse`, `log_abs_det_jacobian`. See [Distributions, constraints, and transforms](./namespaces-distributions.md).

### Root helper groups

Each group has its own beginner guide: [Root math helpers](./namespaces-root-math.md), [Root reductions and type helpers](./namespaces-root-reductions.md), and [Root tensor helpers](./namespaces-root-tensors.md). The group names below are the complete lists documented in those guides. Some root names are aliases of a Tensor method; a few exist only at the root. The root helpers `setSeed`, `getSeed`, and `poisson` are documented in [Random Numbers](./namespaces-random.md).

- Unary math: `abs`, `acos`, `acosh`, `asin`, `asinh`, `atan`, `atanh`, `ceil`, `cos`, `cosh`, `deg2rad`, `exp`, `exp2`, `expm1`, `floor`, `frac`, `frexp`, `heaviside`, `isnan`, `isinf`, `isfinite`, `isposinf`, `isneginf`, `ldexp`, `log`, `log10`, `log1p`, `log2`, `neg`, `rad2deg`, `reciprocal`, `round`, `rsqrt`, `sigmoid`, `sign`, `signbit`, `sin`, `sinh`, `sqrt`, `square`, `tan`, `tanh`, `trunc`, `relu`, `softplus`, `softmax`, `log_softmax`.
- Binary math, comparisons, and bitwise: `add`, `sub`, `mul`, `div`, `true_divide`, `pow`, `atan2`, `hypot`, `logaddexp`, `logaddexp2`, `fmax`, `fmin`, `fmod`, `remainder`, `copysign`, `nextafter`, `floor_divide`, `maximum`, `minimum`, `maximum_tensor`, `clamp`, `clamp_min`, `clamp_max`, `lerp`, `addcmul`, `addcdiv`, `where`, `isclose`, `allclose`, `equal`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `isin`, `logical_and`, `logical_or`, `logical_xor`, `logical_not`, `gcd`, `lcm`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_left_shift`, `bitwise_right_shift`, `bitwise_not`.
- Reductions: `sum`, `mean`, `prod`, `count_nonzero`, `all`, `any`, `min`, `max`, `amin`, `amax`, `aminmax`, `argmin`, `argmax`, `nanargmax`, `nanargmin`, `mode`, `var`, `std`, `nanvar`, `nanstd`, `norm`, `logsumexp`, `sort`, `argsort`, `lexsort`, `topk`, `kthvalue`, `median`, `nanmedian`, `quantile`, `nanquantile`, `histc`, `trapezoid`, `cumsum`, `cumprod`, `cummax`, `cummin`, `logcumsumexp`, `nan_to_num`, `nanmean`, `nansum`.
- Shape: `cat`, `concat`, `concatenate`, `stack`, `vstack`, `row_stack`, `hstack`, `dstack`, `column_stack`, `split`, `chunk`, `tensor_split`, `hsplit`, `vsplit`, `dsplit`, `squeeze`, `unsqueeze`, `reshape`, `view`, `flatten`, `ravel`, `permute`, `transpose`, `swapaxes`, `swapdims`, `movedim`, `moveaxis`, `t`, `expand_as`, `broadcast_to`, `broadcast_shapes`, `broadcast_tensors`, `tile`, `repeat`, `rot90`, `flip`, `fliplr`, `flipud`, `roll`, `narrow`, `select`, `diagonal`, `diag`, `diagflat`, `diag_embed`, `block_diag`, `meshgrid`, `cartesian_prod`, `unflatten`, `atleast_1d`, `atleast_2d`, `atleast_3d`, `unbind`, `tril`, `triu`.
- Creation-like and dtype: `empty`, `empty_like`, `zeros_like`, `ones_like`, `full_like`, `empty_strided`, `rand_like`, `randn_like`, `randint_like`, `as_tensor`, `asarray`, `from_numpy`, `scalar_tensor`, `logspace`, `range`, `clone`, `contiguous`, `detach`, `numel`, `is_nonzero`, `is_tensor`, `isfinite`, `isinf`, `isnan`, `result_type`, `promote_types`, `can_cast`, `is_floating_point`, `is_complex`, `is_signed`, `get_default_dtype`, `set_default_dtype`, `finfo`, `iinfo`, `set_printoptions`, `get_printoptions`.
- Complex helpers: `isreal`, `polar`, `view_as_real`.
- Random and seeding: `setSeed`, `getSeed`, `poisson`.
- Indexing and tensor wrappers: `index_put`, `index_copy`, `index_fill`, `masked_scatter`, `take`, `take_along_dim`, `as_strided`, `argwhere`, `bincount`, `bmm`, `cdist`, `gather`, `index_add`, `index_select`, `masked_fill`, `masked_select`, `mv`, `pdist`, `repeat_interleave`, `scatter_add`, `scatter`, `bilinear`, `einsum`, `outer`, `mm`, `matmul`, `dot`, `vdot`, `kron`, `histogram`.
- Runtime and type stubs: `is_conj`, `is_neg`, `inference_mode`, `is_inference_mode_enabled`, `get_num_threads`, `set_num_threads`, `get_num_interop_threads`, `set_num_interop_threads`, `use_deterministic_algorithms`, `are_deterministic_algorithms_enabled`, `set_flush_denormal`, `get_flush_denormal`.

## Verification

```lua
local Verification = require(workspace.LewaTorch.Verification)
local result = Verification.Run()
-- result: { passed, failed, failures, claims, covered, uncovered, detached, backfail }

local LewaTorchAPI = require(workspace.LewaTorch.VerificationAPI)
LewaTorchAPI.Run(kit)       -- returns total pin count
```

## Next steps

- [Getting Started](./getting-started.md): install LewaTorch and learn the key ideas.
- [Tensors](./tensors.md): the beginner guide to tensors, creation, dtypes, indexing, and operators.
- Tensor topic pages: [Shape methods](./tensors-shape.md), [Basic math](./tensors-math-basic.md), [More math](./tensors-math-more.md), [Misc math](./tensors-math-misc.md), [Linear algebra](./tensors-linalg.md), [Reductions](./tensors-reductions.md), [Boolean and selection](./tensors-selection.md).
- [Autograd](./autograd.md): gradients, graphs, AMP, and `func`.
- [Neural Network Functions](./nn.md): activation, normalization, loss, functional, metric, and initializer guides.
- [Optimizers and Schedulers](./optimizers.md), [Modules](./modules.md), [Core layers](./modules-layers.md), and [Convolution and sequence layers](./modules-conv-sequence.md).
- [Models](./models.md), [Data](./data.md), [Flow Tensors](./flow.md), [I/O and Serialization](./io.md), [Namespaces and Helpers](./namespaces.md), and [Diagnostics and Extending](./tools.md).
