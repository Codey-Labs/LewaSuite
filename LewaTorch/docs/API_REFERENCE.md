# LewaTorch API Reference

Version 6.0.0.

This file lists every function and method exposed by LewaTorch, with its arguments and outputs. It covers:

- 412 public root fields (functions, aliases, constants, and namespace tables), plus `Types.Symbol` and the torch-compatibility namespaces and exports in sections 12-16.
- 152 `Tensor` methods, plus operators and indexing.
- 120 `FlowTensor` methods, plus operators.
- Module, optimizer, and scheduler methods.

Signatures use Luau types. `receiver:name(...)` means a method called with `:`. `?` means optional. `()` as a return type means no value. `...` is a variadic argument or return.

Common types:

```lua
type Tensor = LewaTorch.Types.Tensor
type DType = LewaTorch.Types.DType              -- an Enums.DType value
type Device = LewaTorch.Types.Device            -- an Enums.Device value
type Shape = { number }
type Indices = { number }
type RoundMode = LewaTorch.Types.RoundMode      -- an Enums.RoundMode value
type SliceKey = LewaTorch.Types.SliceKey       -- a numeric slice spec table
type Dataset = LewaTorch.Types.Dataset
type BatchSampler = LewaTorch.Types.BatchSampler
type DataLoaderOptions = LewaTorch.Types.DataLoaderOptions
type SerializedValue = LewaTorch.Types.SerializedValue
type RuntimeValue = LewaTorch.Types.RuntimeValue
type DTypeSpec = LewaTorch.Types.DTypeSpec      -- an Enums.DType value or dtype name
type ComplexTensor = LewaTorch.Types.ComplexTensor -- { real: Tensor, imag: Tensor }
type DataBatch = LewaTorch.Types.DataBatch
type FlowTensor<T> = LewaTorch.Types.FlowTensor<T>
type CheckpointModule = ((...Tensor) -> Tensor) | { forward: (self: CheckpointModule, ...Tensor) -> Tensor }
type GlobalConfig = LewaTorch.Types.GlobalConfig
type TensorConfig = LewaTorch.Types.TensorConfig
type CompiledGraph = LewaTorch.Types.CompiledGraph
type DTypeName = string                         -- e.g. 'float64', 'int64', 'bool'
```

Public API type rule: every exposed function, method, constructor, callback and exported type uses a concrete Luau type on each parameter and return value. Public types never use `any`, `unknown`, or `*error-type*`. Dynamic runtime state uses `RuntimeValue`.

## 1. Root module (`LewaTorch`)

All functions in this section are fields of the table returned by `require(workspace.LewaTorch)`.

### 1.1 Tensor creation

```lua
LewaTorch.new(
    data: number | {number},   -- a tensor argument raises a named error; use t:clone()
    shape: {number}?,
    requires_grad: boolean?,
    dtype: DType?
): Tensor

LewaTorch.tensor(...)  -- alias of LewaTorch.new, same signature
LewaTorch(...)         -- alias of LewaTorch.new, same signature (the module table has __call)

LewaTorch.zeros(
    shape: {number},
    requires_grad: boolean?,
    dtype: DType?
): Tensor

LewaTorch.ones(
    shape: {number},
    requires_grad: boolean?,
    dtype: DType?
): Tensor

LewaTorch.full(
    shape: {number},
    value: number,
    requires_grad: boolean?,
    dtype: DType?
): Tensor

LewaTorch.rand(
    shape: {number},
    min: number?,          -- default 0
    max: number?,          -- default 1
    requires_grad: boolean?,
    dtype: DType?
): Tensor

LewaTorch.randint(
    low: number,      -- inclusive
    high: number,     -- exclusive, must be > low
    shape: {number},
    requires_grad: boolean?,
    dtype: DType?      -- default Float32 tensor with integer values
): Tensor

LewaTorch.randn(
    shape: {number},
    mean: number?,         -- default 0
    std: number?,          -- default 1
    requires_grad: boolean?,
    dtype: DType?          -- default Float32; must be a floating point dtype
): Tensor

LewaTorch.arange(
    start: number,
    stop: number,     -- exclusive
    step: number?,    -- default 1
    requires_grad: boolean?,
    dtype: DType?
): Tensor             -- 1D

LewaTorch.linspace(
    start: number,
    stop: number,     -- inclusive
    steps: number,
    requires_grad: boolean?,
    dtype: DType?
): Tensor             -- 1D, shape {steps}

LewaTorch.eye(
    n: number,
    requires_grad: boolean?,
    dtype: DType?
): Tensor             -- shape {n, n}

LewaTorch.from_buffer(
    buf: buffer,      -- Float64 buffer in row-major order, at least numel * 8 bytes
    shape: {number},
    requires_grad: boolean?,
    dtype: DType?      -- default Float32
): Tensor
```

`new` and `tensor` accept nested tables for `data` at runtime. Every constructor gives each parameter one job: `requires_grad` accepts `true`, `false`, or `nil`, and `dtype` accepts an `Enums.DType` value (for example `LewaTorch.Enums.DType.Float64`), a dtype name/alias (for example `'float64'` or `'f64'`), or `nil`. An unknown dtype name, a number, or a dtype passed in the `requires_grad` slot raises an error.

```lua
local D = LewaTorch.Enums.DType
LewaTorch.zeros({ 2, 2 }, true, D.Float64)          -- Float64, requires_grad = true
LewaTorch.ones({ 2, 2 }, nil, D.Int32)              -- Int32, requires_grad = false
LewaTorch.full({ 2 }, 3, false, D.Float64)          -- Float64 filled with 3
LewaTorch.rand({ 4 }, 0, 1, true, D.Float64)        -- Float64 uniform in [0, 1)
LewaTorch.randn({ 4 }, 5, 0.25, nil, D.Float64)     -- Float64 normal(5, 0.25)
LewaTorch.randint(0, 5, { 4 }, nil, D.Int64)        -- Int64 values 0..4
LewaTorch.arange(0, 5, 1, nil, D.Int64)             -- Int64 {0, 1, 2, 3, 4}
LewaTorch.linspace(0, 1, 3, nil, D.Float64)         -- Float64 {0, 0.5, 1}
LewaTorch.eye(3, true, D.Float64)                   -- Float64 identity, requires_grad = true
LewaTorch.tensor({ 1, 2 }, { 2 }, true, D.Float64)  -- Float64, requires_grad = true
```

### 1.2 Shape, math, and loss helpers

```lua
LewaTorch.cat(tensors: {Tensor}, dim: number): Tensor
LewaTorch.stack(tensors: {Tensor}, dim: number): Tensor
LewaTorch.einsum(equation: string, ...: Tensor): Tensor
LewaTorch.mse_loss(pred: Tensor, target: Tensor): Tensor
LewaTorch.l1_loss(pred: Tensor, target: Tensor): Tensor
LewaTorch.binary_cross_entropy(pred: Tensor, target: Tensor): Tensor
```

`cat`, `stack`, `mse_loss`, `l1_loss`, and `binary_cross_entropy` also accept `FlowTensor` inputs. If a `FlowTensor` is passed, they return a `FlowTensor`.

### 1.3 Checks, config, autograd, and seeding

```lua
LewaTorch.is_tensor(v: Tensor | number | string | boolean | {number}): boolean

LewaTorch.SetConfig(cfg: GlobalConfig): ()
LewaTorch.GetConfig(): GlobalConfig   -- returns a copy

LewaTorch.no_grad(): ()               -- turns autograd recording off
LewaTorch.enable_grad(): ()           -- turns autograd recording on
LewaTorch.set_grad_enabled(flag: boolean): ()
LewaTorch.is_grad_enabled(): boolean

LewaTorch.with_no_grad<T...>(fn: () -> T...): T...
LewaTorch.with_grad<T...>(fn: () -> T...): T...

LewaTorch.seed(n: number): ()         -- integer in 0..2147483647
```

`GlobalConfig` fields: `anomaly: boolean?`, `Parallel: { Workers: number? }?`, `DefaultDType: DType?`, `DefaultDevice: Device?`, `DefaultChunkSize: number?`, `operationYieldCount: number?`.

`TensorConfig` fields: `dtype: DType?`, `device: Device?`, `requires_grad: boolean?`, `retain_grad: boolean?`, `Parallel: { Workers: number? }?`, `ChunkSize: number?`, `cast: boolean?`, `operationYieldCount: number?`.

### 1.4 Graphs and custom kernels

```lua
LewaTorch.Graph<T...>(fn: (T...) -> T...): CompiledGraph

-- CompiledGraph:
graph:execute(...Tensor): Tensor
graph(...Tensor): Tensor        -- __call, same as execute
graph:cacheSize(): number
graph:clear(): ()

LewaTorch.RegisterKernel<O...>(spec: KernelSpec<O...>): KernelCallableOf<O...>
```

`KernelSpec<O...>` fields:

```lua
{
    name: string,
    inputs: number,                  -- positive integer
    forward: (ctx: KernelNumericContext) -> O...,
    outputs: number?,                -- default 1
    backward: ((ctx: KernelNumericContext) -> ...KernelNumberTable)?,
    dtype: DType | DTypeName?,
    shape: Types.KernelShapeSpec?,
    params: Types.KernelParams?,
}
```

`KernelShapeSpec` is `Shape | {Shape} | ((inputShapes: {Shape}) -> Shape | {Shape})`.
`KernelParams` is `{[string]: number | boolean | string | {number}}`.
`KernelNumberTable` is `{[number]: number}` keyed `0 .. numel-1`.

The callable returned by `RegisterKernel` takes one `Tensor` per input plus one optional params table, and returns one `Tensor` per forward output:

```lua
(tensor1: Tensor, ..., tensorN: Tensor, params: Types.KernelParams?) -> ...Tensor
```

### 1.5 Constants and tables

```lua
LewaTorch.Version: string               -- "6.0.0"
LewaTorch.All: Types.SliceAll           -- slice sentinel
LewaTorch._gradEnabled: boolean

LewaTorch.Types: table                  -- Types.Symbol, Types.All, Types.Enums, ...
LewaTorch.Enums: table                  -- all Enums groups (see section 3)
LewaTorch.NN: table
LewaTorch.Modules: table
LewaTorch.Module: table                 -- same table as LewaTorch.Modules.Module
LewaTorch.Flow: table
LewaTorch.Models: table
LewaTorch.Data: table
LewaTorch.IO: table
LewaTorch.Utils: table
LewaTorch.debug: table
```


## 2. `Tensor`

`Tensor` is a table with a metatable. Methods are called with `:`.

### 2.1 Fields and indexing

```lua
shape: Shape
strides: {number}
numel: number
ndim: number
offset: number
dtype: DType
device: Device
layout: Layout
memoryFormat: MemoryFormat
requires_grad: boolean
grad: Tensor?
_storageHandle: StorageHandle
_customOutputIndex: number?
_version: number
_destroyed: boolean
_retain_grad: boolean
OnGradReady: Signal<Tensor>
OnDataChange: Signal<Tensor>
OnShapeChange: Signal<Tensor>
OnDestroy: Signal<Tensor>
OnBackwardComplete: Signal<Tensor>
OnOpRecorded: OpRecordedSignal
OnAsyncComplete: AsyncCompleteSignal
```

Indexing:

```lua
t[i]                            -- number: selects dim-1 index i as a Tensor view (negative counts from the back)
t[{start, stop, step}]          -- table: Python-style slice of dim 1; stop is 1-based and inclusive
t[{All, stop, step}]            -- All (or nil) uses the default bound for that position
t[{ {1, All}, 2 }]              -- multi-dim spec: all rows, column 2, column dim dropped
t[{All, {2, 6, 2}}]             -- multi-dim spec: every row, columns 2, 4, 6
t[{...}] = scalar|Tensor        -- in-place slice write; fixed shape, broadcast + dtype cast
t[i] = number                   -- flat write to element i (negative i counts from the back)
```

Positive-step slices return shared-storage views. Negative-step slices return contiguous copies. `tensor[{...}]` can return a 0D tensor for single-element dim-1 selections. See `LEWATORCH.md` for the full slice rules.

Operators:

```lua
a + b      -- __add: (a: Tensor, b: Tensor | number) -> Tensor
a - b      -- __sub: (a: Tensor, b: Tensor | number) -> Tensor
a * b      -- __mul: (a: Tensor, b: Tensor | number) -> Tensor
a / b      -- __div: (a: Tensor, b: Tensor | number) -> Tensor
a ^ b      -- __pow: (a: Tensor, b: number) -> Tensor
-a         -- __unm: (a: Tensor) -> Tensor
a == b     -- __eq: (a: Tensor, b: Tensor) -> boolean
#a         -- __len: (a: Tensor) -> number        (numel)
tostring(a)-- __tostring: (a: Tensor) -> string
a()        -- __call: (a: Tensor) -> Tensor        (same as a:clone(); takes no arguments)
```

### 2.2 Methods (152)

```lua
tensor:abs(): Tensor
tensor:add(other: Tensor | number): Tensor
tensor:add_(other: Tensor | number): Tensor
tensor:addmm(mat1: Tensor, mat2: Tensor, alpha: number?, beta: number?): Tensor
tensor:all(dim: number?, keepdim: boolean?): Tensor
tensor:allclose(other: Tensor, rtol: number?, atol: number?): boolean
tensor:any(dim: number?, keepdim: boolean?): Tensor
tensor:argmax(dim: number?, keepdim: boolean?): Tensor
tensor:argmin(dim: number?, keepdim: boolean?): Tensor
tensor:argsort(dim: number?, descending: boolean?): Tensor
tensor:backward(opts: Tensor? | BackwardOptions?, legacyCachePath: boolean?): ()
tensor:backward_async(opts: Tensor? | BackwardOptions?, legacyCachePath: boolean?): PromiseType
tensor:bincount(minlength: number?, weights: Tensor?): Tensor
tensor:bmm(other: Tensor): Tensor
tensor:byteCount(): number
tensor:byteSize(): number
tensor:cat(others: {Tensor}, dim: number): Tensor
tensor:cdist(other: Tensor, p_norm: number?): Tensor
tensor:ceil(): Tensor
tensor:chunk(chunks: number, dim: number): {Tensor}
tensor:clamp(min: number, max: number): Tensor
tensor:clone(): Tensor
tensor:compile(): Tensor
tensor:contiguous(): Tensor
tensor:copy_(source: Tensor): Tensor
tensor:cos(): Tensor
tensor:cross(other: Tensor, dim: number?): Tensor
tensor:cumprod(dim: number): Tensor
tensor:cumsum(dim: number): Tensor
tensor:destroy(): ()
tensor:detach(): Tensor
tensor:diag(offset: number?): Tensor
tensor:div(other: Tensor | number): Tensor
tensor:div_(other: Tensor | number): Tensor
tensor:dot(other: Tensor): Tensor
tensor:elemOffset(): number
tensor:elementSize(): number
tensor:eq(other: Tensor | number): Tensor
tensor:exp(): Tensor
tensor:expand(shape: Shape): Tensor
tensor:fill_(value: number | UInt64Value | Int64Value | UInt128Value | Int128Value): Tensor
tensor:flatten(startDim: number?, endDim: number?): Tensor
tensor:flip(dims: {number}?): Tensor
tensor:floor(): Tensor
tensor:frac(): Tensor
tensor:frobenius(): Tensor
tensor:gather(dim: number, index: Tensor): Tensor
tensor:ge(other: Tensor | number): Tensor
tensor:get(indices: Indices): number | UInt64Value | Int64Value | UInt128Value | Int128Value
tensor:getByteCount(): number
tensor:getByteSize(): number
tensor:get_config(): TensorConfig
tensor:gt(other: Tensor | number): Tensor
tensor:hadamard(other: Tensor): Tensor
tensor:in_place(fn: (Tensor) -> ()): Tensor
tensor:index_add(dim: number, index: Tensor, src: Tensor): Tensor
tensor:index_select(dim: number, indices: Tensor): Tensor
tensor:is_contiguous(): boolean
tensor:is_same_shape(other: Tensor): boolean
tensor:isclose(other: Tensor, rtol: number?, atol: number?): Tensor
tensor:isfinite(): Tensor
tensor:isinf(): Tensor
tensor:isnan(): Tensor
tensor:item(): number | UInt64Value | Int64Value | UInt128Value | Int128Value
tensor:kron(other: Tensor): Tensor
tensor:kthvalue(k: number, dim: number?): (Tensor, Tensor)
tensor:le(other: Tensor | number): Tensor
tensor:log(base: number | Tensor?): Tensor
tensor:log10(): Tensor
tensor:log10_(): Tensor
tensor:log1p(): Tensor
tensor:log1p_(): Tensor
tensor:log2(): Tensor
tensor:log2_(): Tensor
tensor:log_(base: number | Tensor?): Tensor
tensor:log_softmax(dim: number?): Tensor
tensor:logical_bytes(): number
tensor:logsumexp(dim: number?, keepdim: boolean?): Tensor
tensor:lt(other: Tensor | number): Tensor
tensor:map(fn: UnaryOp): Tensor
tensor:map2(other: Tensor, fn: BinaryOp): Tensor
tensor:map_(fn: UnaryOp): Tensor
tensor:masked_fill(mask: Tensor, value: number): Tensor
tensor:masked_select(mask: Tensor): Tensor
tensor:matmul(other: Tensor): Tensor  -- 2-D x 2-D kernel; 1-D·1-D -> dot ({1}), 2-D·1-D -> mv, 1-D x 2-D -> squeeze, N-D batched -> broadcast expand + bmm (174gq)
tensor:max(dim: number?, keepdim: boolean?): Tensor  -- dim backward = first-winner scatter via shared Core.Tensor.Op.MaxMinBackward span helper (tasks 213/215)
tensor:maximum(other: Tensor | number): Tensor  -- elementwise max; autograd matches root maximum (task 183a)
tensor:mean(dim: number?, keepdim: boolean?): Tensor
tensor:median(dim: number?): (Tensor, Tensor)
tensor:min(dim: number?, keepdim: boolean?): Tensor  -- dim backward shares the MaxMinBackward span scatter; flattened reference at _G.__lewaTorchMaxBwdGeneralRef=true
tensor:minimum(other: Tensor | number): Tensor  -- elementwise min; autograd matches root minimum (task 183a)
tensor:mul(other: Tensor | number): Tensor
tensor:mul_(other: Tensor | number): Tensor
tensor:mv(vec: Tensor): Tensor
tensor:narrow(dim: number, start: number, length: number): Tensor
tensor:nbytes(): number
tensor:ne(other: Tensor | number): Tensor
tensor:neg(): Tensor
tensor:norm(p: number?, dim: number?, keepdim: boolean?): Tensor
tensor:numBytes(): number
tensor:outer(other: Tensor): Tensor
tensor:pdist(p_norm: number?): Tensor
tensor:permute(order: Indices): Tensor
tensor:pow(exponent: number): Tensor
tensor:prod(dim: number?, keepdim: boolean?): Tensor
tensor:reciprocal(): Tensor
tensor:release_grad(): boolean
tensor:relu(): Tensor
tensor:repeat_interleave(repeats: number | Tensor, dim: number?): Tensor
tensor:repeat_tensor(repeats: Indices): Tensor
tensor:requires_grad_(flag: boolean): Tensor
tensor:reshape(shape: Shape): Tensor
tensor:retain_grad(): Tensor
tensor:round(ndigits: number?, mode: RoundMode?): Tensor
tensor:scatter_(dim: number, index: Tensor, src: Tensor | number): Tensor
tensor:scatter_add(dim: number, index: Tensor, src: Tensor): Tensor
tensor:select(dim: number, index: number): Tensor
tensor:set_(indices: Indices, value: number | UInt64Value | Int64Value | UInt128Value | Int128Value): ()
tensor:set_config(config: TensorConfig): Tensor
tensor:sigmoid(): Tensor
tensor:sign(): Tensor
tensor:sin(): Tensor
tensor:size(dim: number?): number
tensor:softmax(dim: number?): Tensor
tensor:sort(dim: number?, descending: boolean?): (Tensor, Tensor)
tensor:split(size: number, dim: number): {Tensor}
tensor:sqrt(): Tensor
tensor:square(): Tensor
tensor:squeeze(dim: number?): Tensor
tensor:stack(others: {Tensor}, dim: number): Tensor
tensor:std(dim: number?, keepdim: boolean?, unbiased: boolean?): Tensor
tensor:sub(other: Tensor | number): Tensor
tensor:sub_(other: Tensor | number): Tensor
tensor:sum(dim: number?, keepdim: boolean?): Tensor
tensor:sum_expr(dim: Indices?, fn: (ctx: SumContext) -> number): Tensor
tensor:t(): Tensor
tensor:tan(): Tensor
tensor:tanh(): Tensor
tensor:to(dtype: DType | DTypeName): Tensor
tensor:toString(precision: number?): string
tensor:debug(): TensorDebugInfo -- snapshot of fields, raw keys/values, methods, signals, storage
tensor:to_buffer(): buffer
tensor:to_nested_table(): NestedTable | number
tensor:to_table(): {number}
tensor:topk(k: number, dim: number?, largest: boolean?, sorted: boolean?): (Tensor, Tensor)
tensor:trace(): Tensor
tensor:transpose(dim0: number, dim1: number): Tensor
tensor:tril(k: number?): Tensor
tensor:triu(k: number?): Tensor
tensor:unsqueeze(dim: number): Tensor
tensor:var(dim: number?, keepdim: boolean?, unbiased: boolean?): Tensor
tensor:view(shape: Shape): Tensor
tensor:where(condition: Tensor, y: Tensor): Tensor
tensor:zero_(): Tensor
tensor:zero_grad(): ()
```

Method notes:

- `get` and `set_` take a 1-based coordinate table. Wide integer dtypes return or accept `UInt64Value`, `Int64Value`, `UInt128Value`, or `Int128Value` instead of a Lua number.
- `to(dtype)` accepts an `Enums.DType` value or a dtype name string (for example `'float64'` or `'f64'`). Unknown names and non-dtype values raise.
- `bincount(minlength?, weights?)` accepts an optional non-negative integer `minlength` and an optional Float32/Float64 `weights` tensor of the same 1-D length; extra arguments raise. The root wrapper also accepts PyTorch order `bincount(input, weights?, minlength?)`. Its bins are 0-based and it is not differentiable.
- `repeat_interleave(repeats, dim?)`: `repeats` is a positive integer or a 1D Tensor of per-element counts.
- `topk`, `sort`, `kthvalue`, and `median` return two values: values and indices.
- `argsort` returns only the indices tensor.
- `map(fn)` also accepts an optional second derivative callback `dfn: ((number) -> number)?` at runtime.
- `round(ndigits?, mode?)`: `ndigits` defaults to 0 and `mode` defaults to `Enums.RoundMode.HalfToEven`. Floating-point tensors only.
- `backward(opts?, legacyCachePath?)`: `opts` is a gradient `Tensor` or `{ grad: Tensor?, useCache: boolean?, retainGraph: boolean?, createGraph: boolean? }`.
- `retain_grad` and `requires_grad_` return `self`.
- `elementSize` and `getByteSize` return the per-element byte size. `logical_bytes` returns `numel * elementSize`. `nbytes`, `byteCount`, `getByteCount`, `byteSize`, and `numBytes` return the total allocated storage bytes (for a view this is the whole shared buffer). `elemOffset` returns the offset in elements from the start of the storage.
- `clone` copies data. `detach` shares data and removes the autograd history. `t()` with no arguments makes the same independent copy as `t:clone()`.
- `destroy` releases the tensor's storage reference.


## 3. Enums, `Types`, and shared helper types

### 3.1 `LewaTorch.Enums`

`LewaTorch.Enums` (also `LewaTorch.Types.Enums`) contains these frozen groups. Each value is a symbol; compare with `==`.

```lua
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

### 3.2 `LewaTorch.Types` runtime fields and function

```lua
Types.Symbol(label: string): {}                       -- creates a new symbol userdata
Types.All: SliceAll                                   -- same sentinel as LewaTorch.All
Types.Enums: table                                    -- the Enums table above
Types.RoundModeNames: {[RoundMode]: string}           -- stable string keys for round modes
Types.DeviceEnum: table
Types.DTypeEnum: table
Types.RepresentationEnum: table
```

Shared type aliases used in this file:

```lua
type BackwardOptions = { grad: Tensor?, useCache: boolean?, retainGraph: boolean?, createGraph: boolean? }
type UnaryOp = (value: number) -> number
type BinaryOp = (a: number, b: number) -> number
type VariadicOp = (values: {number}) -> number
type NestedTable = { number | NestedTable }
type DataBatch = { inputs: Tensor, targets: Tensor? }
type BenchmarkStats = { iters: number, warmup: number, total: number, mean: number, min: number, max: number }
type BenchmarkComparison = { a: BenchmarkStats, b: BenchmarkStats, speedup: number, faster: string }
type SuggestWorkersOptions = { maxWorkers: number?, minElementsPerWorker: number? }
type BitRangeResult = {
    min: number, max: number, bits: number, signed: boolean,
    isFloat: boolean, isInteger: boolean, isBoolean: boolean, label: string,
    smallestPositive: number?, epsilon: number?,
}
```


## 4. `LewaTorch.NN`

`LewaTorch.NN` has the submodules below. Every `NN.Functional` function also accepts `FlowTensor` inputs and then returns `FlowTensor` outputs (wrapped by `Flow.Interop`).

### 4.1 `NN.Activations` (26 functions)

All return a new `Tensor` with the same shape as the input, except `glu`, `reglu`, `geglu`, and `swiglu` (see below).

```lua
Activations.relu(x: Tensor): Tensor
Activations.relu6(x: Tensor): Tensor
Activations.leaky_relu(x: Tensor, negativeSlope: number?): Tensor
Activations.prelu(x: Tensor, weight: Tensor): Tensor
Activations.rrelu(x: Tensor, lower: number?, upper: number?, training: boolean?): Tensor
Activations.elu(x: Tensor, alpha: number?): Tensor
Activations.celu(x: Tensor, alpha: number?): Tensor
Activations.selu(x: Tensor): Tensor
Activations.sigmoid(x: Tensor): Tensor
Activations.tanh(x: Tensor): Tensor
Activations.hardtanh(x: Tensor, minValue: number?, maxValue: number?): Tensor
Activations.hardsigmoid(x: Tensor): Tensor
Activations.hardswish(x: Tensor): Tensor
Activations.gelu(x: Tensor): Tensor
Activations.gelu_exact(x: Tensor): Tensor
Activations.silu(x: Tensor): Tensor
Activations.mish(x: Tensor): Tensor
Activations.softplus(x: Tensor, beta: number?, threshold: number?): Tensor
Activations.softsign(x: Tensor): Tensor
Activations.logsigmoid(x: Tensor): Tensor
Activations.glu(x: Tensor, dim: number?): Tensor
Activations.reglu(x: Tensor, dim: number?): Tensor
Activations.geglu(x: Tensor, dim: number?): Tensor
Activations.swiglu(x: Tensor, dim: number?): Tensor
Activations.softmax(x: Tensor, dim: number?): Tensor
Activations.log_softmax(x: Tensor, dim: number?): Tensor
```

`glu`, `reglu`, `geglu`, and `swiglu` split the selected dimension (default: the last dimension) into two equal halves and return that dimension at half size. The selected dimension size must be even.

### 4.2 `NN.Norm` (3 functions)

```lua
Norm.layer_norm(x: Tensor, normalizedShape: Shape, weight: Tensor?, bias: Tensor?, eps: number?): Tensor
Norm.rms_norm(x: Tensor, normalizedShape: Shape, weight: Tensor?, eps: number?): Tensor
Norm.group_norm(x: Tensor, numGroups: number, weight: Tensor?, bias: Tensor?, eps: number?): Tensor
```

### 4.3 `NN.Losses` (18 functions)

```lua
type CrossEntropyOptions = { label_smoothing: number?, ignore_index: number?, reduction: string?, shift: boolean? }

Losses.mse_loss(prediction: Tensor, target: Tensor): Tensor
Losses.l1_loss(prediction: Tensor, target: Tensor): Tensor
Losses.smooth_l1_loss(prediction: Tensor, target: Tensor, beta: number?): Tensor
Losses.huber_loss(prediction: Tensor, target: Tensor, delta: number?): Tensor
Losses.binary_cross_entropy(prediction: Tensor, target: Tensor): Tensor
Losses.binary_cross_entropy_with_logits(logits: Tensor, target: Tensor): Tensor
Losses.nll_loss(input: Tensor, target: Tensor, opts: { reduction: string? }?): Tensor  -- reduction = "mean" (default) | "sum" | "none"
Losses.cross_entropy(input: Tensor, target: Tensor, opts: CrossEntropyOptions?): Tensor
Losses.kl_div(input: Tensor, target: Tensor): Tensor
Losses.margin_ranking_loss(input1: Tensor, input2: Tensor, target: Tensor, margin: number?): Tensor
Losses.hinge_embedding_loss(input: Tensor, target: Tensor, margin: number?): Tensor
Losses.triplet_margin_loss(anchor: Tensor, positive: Tensor, negative: Tensor, margin: number?, p: number?): Tensor
Losses.cosine_embedding_loss(x1: Tensor, x2: Tensor, target: Tensor, margin: number?): Tensor
Losses.poisson_nll_loss(input: Tensor, target: Tensor, logInput: boolean?, full: boolean?, eps: number?): Tensor
Losses.gaussian_nll_loss(input: Tensor, target: Tensor, variance: Tensor, full: boolean?, eps: number?): Tensor
Losses.ctc_loss(logProbabilities: Tensor, targets: Tensor, inputLengths: Tensor, targetLengths: Tensor, blank: number?, reduction: string?): Tensor
Losses.pairwise_distance(x1: Tensor, x2: Tensor, p: number?, eps: number?): Tensor
Losses.cosine_similarity(x1: Tensor, x2: Tensor, dim: number?, eps: number?): Tensor
```

### 4.4 `NN.Functional` (108 functions)

Every function here returns a `Tensor` unless noted. Functions that alias `Activations`, `Norm`, or `Losses` have the same arguments and outputs.

```lua
Functional.adaptive_avg_pool1d(input: Tensor, outputSize: number): Tensor
Functional.adaptive_avg_pool2d(input: Tensor, outputSize: {number}): Tensor
Functional.adaptive_avg_pool3d(input: Tensor, outputSize: {number}): Tensor
Functional.adaptive_max_pool1d(input: Tensor, outputSize: number): Tensor
Functional.adaptive_max_pool2d(input: Tensor, outputSize: {number}): Tensor
Functional.adaptive_max_pool3d(input: Tensor, outputSize: {number}): Tensor
Functional.addmm(input: Tensor, mat1: Tensor, mat2: Tensor, beta: number?, alpha: number?): Tensor
Functional.alibi(attentionScores: Tensor, slopes: Tensor): Tensor
Functional.alpha_dropout(x: Tensor, p: number?, training: boolean?): Tensor
Functional.avg_pool1d(input: Tensor, kernelSize: number, stride: number?, padding: number?, ceilMode: boolean?, countIncludePad: boolean?): Tensor
Functional.avg_pool2d(input: Tensor, kernelSize: number | {number}, stride: number | {number}?, padding: number | {number}?, ceilMode: boolean?, countIncludePad: boolean?): Tensor
Functional.avg_pool3d(input: Tensor, kernelSize: number | {number}, stride: number | {number}?, padding: number | {number}?, ceilMode: boolean?, countIncludePad: boolean?): Tensor
-- avg_pool1d/2d/3d: countIncludePad defaults to true (divide by the full kernel area); pass false to divide each window by its in-bounds tap count (task 218).
Functional.bernoulli(input: Tensor, rng: (() -> number)?): Tensor
Functional.bilinear(input1: Tensor, input2: Tensor, weight: Tensor, bias: Tensor?): Tensor
-- Functional-only: there is no Tensor:bilinear method (task 239); SC.bilinear/the root wrapper forward here.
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
-- conv_transpose2d/3d backward is the span gather/correlation in Execution/ConvTransposeBackward (task 224); outputPadding=1 hand-pinned (task 225).
-- Execution.Operation.Register asserts on duplicate names; Operation.RegisteredNames() lists every registration in order (task 226). Ops/Convolution owns conv2d/conv3d/conv_transpose2d/conv_transpose3d.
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
Functional.elu(x: Tensor, alpha: number?): Tensor
Functional.embedding(weight: Tensor, indices: Tensor): Tensor
Functional.feature_alpha_dropout(x: Tensor, p: number?, training: boolean?): Tensor
Functional.gaussian_nll_loss(input: Tensor, target: Tensor, variance: Tensor, full: boolean?, eps: number?): Tensor
Functional.geglu(x: Tensor, dim: number?): Tensor
Functional.gelu(x: Tensor): Tensor
Functional.gelu_exact(x: Tensor): Tensor
Functional.glu(x: Tensor, dim: number?): Tensor
Functional.group_norm(x: Tensor, numGroups: number, weight: Tensor?, bias: Tensor?, eps: number?): Tensor
Functional.hadamard(input: Tensor, other: Tensor): Tensor
Functional.hardsigmoid(x: Tensor): Tensor
Functional.hardswish(x: Tensor): Tensor
Functional.hardtanh(x: Tensor, minValue: number?, maxValue: number?): Tensor
Functional.hinge_embedding_loss(input: Tensor, target: Tensor, margin: number?): Tensor
Functional.huber_loss(prediction: Tensor, target: Tensor, delta: number?): Tensor
Functional.kl_div(input: Tensor, target: Tensor): Tensor
Functional.kron(input: Tensor, other: Tensor): Tensor
Functional.l1_loss(prediction: Tensor, target: Tensor): Tensor
Functional.layer_norm(x: Tensor, normalizedShape: Shape, weight: Tensor?, bias: Tensor?, eps: number?): Tensor
Functional.leaky_relu(x: Tensor, negativeSlope: number?): Tensor
Functional.linear(x: Tensor, weight: Tensor, bias: Tensor?): Tensor
Functional.log_softmax(x: Tensor, dim: number?): Tensor
Functional.logsigmoid(x: Tensor): Tensor
Functional.logsumexp(x: Tensor, dim: number?, keepDim: boolean?): Tensor
Functional.margin_ranking_loss(input1: Tensor, input2: Tensor, target: Tensor, margin: number?): Tensor
Functional.matmul(input: Tensor, other: Tensor): Tensor
Functional.max_pool1d(input: Tensor, kernelSize: number, stride: number?, padding: number?, dilation: number?, ceilMode: boolean?): Tensor
Functional.max_pool2d(input: Tensor, kernelSize: number | {number}, stride: number | {number}?, padding: number | {number}?, dilation: number | {number}?, ceilMode: boolean?): Tensor
Functional.max_pool3d(input: Tensor, kernelSize: number | {number}, stride: number | {number}?, padding: number | {number}?, dilation: number | {number}?, ceilMode: boolean?): Tensor
Functional.mish(x: Tensor): Tensor
Functional.mm(input: Tensor, other: Tensor): Tensor
Functional.mse_loss(prediction: Tensor, target: Tensor): Tensor
Functional.multi_head_attention(query: Tensor, key: Tensor, value: Tensor, numHeads: number, inProjectionWeight: Tensor?, inProjectionBias: Tensor?, outProjectionWeight: Tensor?, outProjectionBias: Tensor?, dropout: number?, training: boolean?): Tensor
Functional.multinomial(input: Tensor, numSamples: number, replacement: boolean?, rng: (() -> number)?): Tensor
Functional.mv(input: Tensor, vector: Tensor): Tensor
Functional.nll_loss(input: Tensor, target: Tensor, opts: { reduction: string? }?): Tensor  -- reduction = "mean" (default) | "sum" | "none"
Functional.normal(input: Tensor, mean: number?, std: number?, rng: (() -> number)?): Tensor
Functional.one_hot(indices: Tensor, numClasses: number): Tensor
Functional.outer(input: Tensor, other: Tensor): Tensor
Functional.pack_padded_sequence(input: Tensor, lengths: Tensor, batchFirst: boolean?, enforceSorted: boolean?): Tensor
Functional.pad(input: Tensor, padding: {number}, mode: string?, value: number?): Tensor
-- pad: mode "constant" is differentiable (built from narrow/cat borders); replicate/reflect/circular raise on a grad-tracking input (task 223).
Functional.pad_packed_sequence(input: Tensor, batchFirst: boolean?, paddingValue: number?): Tensor
Functional.pad_sequence(sequences: {Tensor}, batchFirst: boolean?, paddingValue: number?): Tensor
Functional.pairwise_distance(x1: Tensor, x2: Tensor, p: number?, eps: number?): Tensor
Functional.pdist(x: Tensor, p: number?): Tensor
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
Functional.softmax(x: Tensor, dim: number?): Tensor
Functional.softplus(x: Tensor, beta: number?, threshold: number?): Tensor
Functional.softsign(x: Tensor): Tensor
Functional.swiglu(x: Tensor, dim: number?): Tensor
Functional.tanh(x: Tensor): Tensor
Functional.trace(input: Tensor): Tensor
Functional.tril(input: Tensor, diagonal: number?): Tensor
Functional.triplet_margin_loss(anchor: Tensor, positive: Tensor, negative: Tensor, margin: number?, p: number?): Tensor
Functional.triu(input: Tensor, diagonal: number?): Tensor
Functional.uniform(input: Tensor, from: number?, to: number?, rng: (() -> number)?): Tensor
Functional.vdot(input: Tensor, other: Tensor): Tensor
```

### 4.5 `NN.Metrics` (11 functions)

`perplexity`, `accuracy`, `topk_accuracy`, `binary_accuracy`, `sparsity`, and scalar `quantiles` return Lua numbers; `quantiles` with a table returns a number array. `precision_recall_f1` returns a table of number arrays. `confusion_matrix`, `mean_squared_error`, `mean_absolute_error`, and `histogram` return `Tensor`. Predictions are logits `[N, C]` or 1-based class indices `[N]`; targets are 1-based class indices `[N]`.

When `pred` is 2-D logits, pass `numClasses` explicitly to `confusion_matrix` and `precision_recall_f1`. On the current runtime, omitting it fails because `idx:max()` on the Int64 class-index tensor raises a kernel error.

```lua
Metrics.perplexity(meanCE: number): number
Metrics.accuracy(pred: Tensor, target: Tensor): number
Metrics.topk_accuracy(pred: Tensor, target: Tensor, k: number?): number
Metrics.binary_accuracy(pred: Tensor, target: Tensor, threshold: number?): number
Metrics.confusion_matrix(pred: Tensor, target: Tensor, numClasses: number?): Tensor
Metrics.precision_recall_f1(pred: Tensor, target: Tensor, numClasses: number?): { precision: { number }, recall: { number }, f1: { number } }
Metrics.mean_squared_error(pred: Tensor, target: Tensor): Tensor
Metrics.mean_absolute_error(pred: Tensor, target: Tensor): Tensor
Metrics.histogram(values: Tensor, bins: number?, minValue: number?, maxValue: number?): Tensor
-- Task 202: reads values via Kernels.Store.readFlatInto (span walk; strided inputs are normalised first); counts unchanged.
Metrics.quantiles(values: Tensor, ps: number | {number}): number | {number}
-- Task 203: nearest-rank order statistic, no interpolation: sorted[clamp(ceil(p*n), 1, n)]; p in [0,1]; values non-empty.
Metrics.sparsity(values: Tensor): number
-- Task 203: fraction of values exactly == 0; empty tensor returns 0.
```

### 4.6 `NN.Image`, `NN.Checkpoint`, and `NN.Einsum`

```lua
-- NN.Image
Image.interpolate(input: Tensor, size: { number }, mode: string?, opts: { align_corners: boolean? }?): Tensor
-- mode (default "nearest"): "nearest" | "bilinear" | "area" (adaptive avg-pool windows, task 207) |
-- "bicubic" (Keys a=-0.5, exact for quadratics in the interior, task 207).
-- Pass "area" explicitly when shrinking; default remains "nearest" for PyTorch compatibility.
Image.recommendedMode(input: Tensor, size: { number }): string
-- Returns "area" only when both H_out < H_in and W_out < W_in, else "nearest" (task 207b).
-- Differentiable (task 205/207): bilinear backward scatters grad * weights to the four corners;
-- nearest/area scatter to the selected cell/window; bicubic scatters over the 4x4 taps.
-- Modules.Upsample (task 205; in Modules/Extra.luau, exported by Modules aggregate)
Modules.Upsample.new(size: number | {number}, mode: string?, opts: {align_corners: boolean?}?): Module
-- forward(input) delegates to Image.interpolate(input, {H_out, W_out}, mode, opts).

-- NN.Checkpoint: runs module forward with autograd off and records one recompute node.
-- Captures/restores Core.RNG around recompute so Dropout masks match (task 208);
-- non-function/non-table segment (or table without forward) raises segment error (211a).
-- Accepts one Tensor, a list/tuple table of Tensors, or varargs; returns one grad per input (task 209).
Checkpoint.checkpoint(module: CheckpointModule, ...: Tensor): Tensor
-- Core.RNG (task 208): deterministic xorshift32 stream used by Dropout by default.
RNG.seed(n: number)            -- integer 0..2147483647; 0 maps to state 1
RNG.get_state(): number        -- current 32-bit state
RNG.set_state(s: number)       -- integer 0..4294967295; 0 maps to 1
RNG.initial_seed(): number
RNG.next_u32(): number         -- advances state, returns next uint32
RNG.uniform(): number          -- next_u32() / 2^32
-- `module` is a function (Tensor) -> Tensor or an object with a forward method.
-- If `input.requires_grad` is false, returns a plain detached tensor with no checkpoint node.

-- NN.Einsum (task 196: ellipsis "...ij,...jk->...ik" and trailing {optimize = boolean?})
Einsum.einsum(equation: string, ...: Tensor | {optimize: boolean?}): Tensor
-- Missing trailing options means optimize = false (left-to-right broadcast for 3+ operands).
-- optimize = true greedily contracts the smallest intermediate pair; same values (float tolerance).
```

### VerificationAPI modules (task 196a)

`LewaTorch.VerificationAPI` is the dispatcher; its pins live in the sibling modules `VerificationAPIPart1`,
`VerificationAPIPart2`, and `VerificationAPIPart3`, called in that order with the same labels and seed. `Run(kit)`
returns the total pin count.

### Diagnostics.Watch (`Diagnostics/Watch.luau`, task 204; root `LewaTorch.Diagnostics.watch`)

```lua
LewaTorch.Diagnostics.watch(name: string, tensor: Tensor, opts: {bins: number?}?): {name, step, count, mean, min, max, sparsity, hist}
Watch.watch(name: string, tensor: Tensor, opts: {bins: number?}?): {name, step, count, mean, min, max, sparsity, hist}
Watch.step(): ()  -- explicit training-step boundary; folds current per-name accumulators into the epoch
Watch.records(name: string?): {Record} | {[string]: {Record}}  -- open-step snapshots only (copies)
Watch.stats(): {names: number, steps: number, current: number, histCells: number}  -- streaming memory shape
Watch.summary(label: string?): string  -- closes the open step, prints one line per name, clears the epoch, returns the report
Watch.reset(): ()
Watch.setPrinter(fn: ((string) -> ())?): ()  -- nil restores print; used to observe the summary line
```

Records are compact snapshots (no tensor or element history retained); multiple watches of a name in one step form one
record after `Watch.step()`, and memory stays O(names * bins) for any number of steps (task 204a). `summary` prints one
line per watched name and clears the epoch. Empty names, non-tensors, non-positive/non-integer bins and a bins change for
a name inside one step are refused.

### 4.7 `NN.Optimizers` (13 functions)

`ParameterSource = {Tensor} | Module`. `opts` tables are optional; each field has a default.

```lua
Optimizers.SGD(params: ParameterSource, opts: {lr: number?, momentum: number?, weight_decay: number?, nesterov: boolean?}?): Optimizer
Optimizers.Adam(params: ParameterSource, opts: {lr: number?, betas: {number}?, eps: number?, weight_decay: number?, amsgrad: boolean?}?): Optimizer
Optimizers.AdamW(params: ParameterSource, opts: {lr: number?, betas: {number}?, eps: number?, weight_decay: number?, amsgrad: boolean?}?): Optimizer
Optimizers.StepLR(opt: Optimizer, opts: {step_size: number?, gamma: number?}?): Scheduler
Optimizers.ExponentialLR(opt: Optimizer, opts: {gamma: number?}?): Scheduler
Optimizers.CosineAnnealingLR(opt: Optimizer, opts: {T_max: number?, eta_min: number?}?): Scheduler
Optimizers.ReduceLROnPlateau(opt: Optimizer, opts: {factor: number?, patience: number?, min_lr: number?, mode: string?, min_delta: number?}?): Scheduler
Optimizers.WarmupCosineLR(opt: Optimizer, opts: {warmup_steps: number?, total_steps: number?, eta_min: number?}?): Scheduler
Optimizers.LinearWarmup(opt: Optimizer, opts: {warmup_steps: number?}?): Scheduler
Optimizers.warmupCosineLR(step: number, baseLR: number, warmup: number, total: number, minLR: number?): number
Optimizers.stepDecayLR(step: number, baseLR: number, stepSize: number, gamma: number, minLR: number?): number
Optimizers.clip_grad_norm_(params: ParameterSource, maxNorm: number, normType: number?): number
Optimizers.clip_grad_value_(params: ParameterSource, clipValue: number): ()
```

`clip_grad_value_` returns `()`.

Objects returned by the optimizer and scheduler constructors have these methods:

```lua
-- Optimizer
opt:step(): ()
opt:zero_grad(set_to_none: boolean?): ()
opt:get_lr(): number
opt:set_lr(v: number): ()
opt:state_dict(): OptimizerState
opt:load_state_dict(incoming: OptimizerStateInput): Optimizer

-- Scheduler
sched:step(metric: number?): ()
sched:get_lr(): number
sched:state_dict(): SchedulerState
sched:load_state_dict(incoming: SchedulerStateInput): Scheduler
```

`OptimizerState` fields: `states: {[number]: Tensor | {m: Tensor, v: Tensor, max_v: Tensor?, t: number}}`, `count: number`, `lr: number`, `momentum: number?`, `weight_decay: number?`, `betas: {number}?`, `eps: number?`, `decoupled: boolean?`, `nesterov: boolean?`, `amsgrad: boolean?`, `kind: string`, `strict: boolean?`.

`SchedulerState` fields: `last`, `step_size`, `gamma`, `base`, `T_max`, `eta_min`, `warmup_steps`, `patience`, `factor`, `best`, `bad`, `lr` (all `number?`), `format: number`, `strict: boolean?`.


## 5. `LewaTorch.Modules` and `LewaTorch.Module`

`LewaTorch.Module` is the same table as `LewaTorch.Modules.Module`. Every module instance inherits the base methods below, is callable as `module(input)`, and has `module:forward(input)`.

### 5.1 Base `Module` class (21 functions)

```lua
Module.BeginSkipInit(): boolean
Module.EndSkipInit(prev: boolean): ()
Module.Extend(base: Module?): ModuleClass
Module.new(name: string?): Module
Module:register_parameter(name: string, tensor: Tensor): ()
Module:register_buffer(name: string, tensor: Tensor): ()
Module:register_module(name: string, module: Module): ()
Module:parameters(recurse: boolean?): {Tensor}
Module:buffers(recurse: boolean?): {Tensor}
Module:children(): {[string]: Module}
Module:named_parameters(prefix: string?): {[string]: Tensor}
Module:state_dict(): {[string]: Tensor}
Module:state_names(): {string}
Module:load_state_dict(state: {[string]: Tensor}, strict: boolean?): ()
Module:train(mode: boolean?, path: {[Module]: boolean}?, done: {[Module]: boolean}?): Module
Module:eval(): Module
Module:is_training(): boolean
Module:forward(input: Tensor): Tensor
Module:set_dtype(dtype: DType | DTypeName): Module
Module:zero_grad(recurse: boolean?, set_to_none: boolean?): ()
Module.__call(self: Module, input: Tensor): Tensor
```

Base fields: `_name: string`, `_parameters: {[string]: Tensor}`, `_buffers: {[string]: Tensor}`, `_modules: {[string]: Module}`, `_training: boolean`.

### 5.2 Module classes

Each listed class lives under `LewaTorch.Modules.<Name>`. Every instance also has `:forward(input: Tensor)` from its class (all return `Tensor` except where noted), plus all base methods. Every module class table also has `__call = Module.__call`: `<Class>.__call(self: Module, input: Tensor): Tensor`.

```lua
-- Linear: fields weight {out_features, in_features}, bias?
Linear.new(in_features: number, out_features: number, useBias: boolean?): Linear
Linear:forward(input: Tensor): Tensor

-- Sequential: field _ordered: {Module}
Sequential.new(modules: {Module}): Sequential
Sequential:forward(input: Tensor): Tensor
Sequential:add_module(name: string, module: Module): Sequential

-- Embedding: fields num_embeddings, embedding_dim, weight {num_embeddings, embedding_dim}
Embedding.new(num_embeddings: number, embedding_dim: number): Embedding
Embedding:forward(input: Tensor): Tensor

-- Activation-style modules
ReLU.new(): ReLU
ReLU:forward(input: Tensor): Tensor
Gelu.new(): Gelu
Gelu:forward(input: Tensor): Tensor
Sigmoid.new(): Sigmoid
Sigmoid:forward(input: Tensor): Tensor
Tanh.new(): Tanh
Tanh:forward(input: Tensor): Tensor
SiLU.new(): SiLU
SiLU:forward(input: Tensor): Tensor
LeakyReLU.new(negativeSlope: number?): LeakyReLU       -- field negativeSlope
LeakyReLU:forward(input: Tensor): Tensor
ELU.new(alpha: number?): ELU                           -- field alpha
ELU:forward(input: Tensor): Tensor
Softplus.new(beta: number?, threshold: number?): Softplus  -- fields beta, threshold
Softplus:forward(input: Tensor): Tensor
Softmax.new(dim: number?): Softmax                     -- field dim
Softmax:forward(input: Tensor): Tensor
Dropout.new(p: number?, rng: (() -> number)?): Dropout -- fields p, _rng; default rng = Core.RNG.uniform
Dropout:forward(input: Tensor): Tensor -- detached mask; backward dx = grad * mask

-- Normalization: fields weight (and bias for LayerNorm), normalizedShape, eps
LayerNorm.new(normalizedShape: Shape | number, eps: number?): LayerNorm
LayerNorm:forward(input: Tensor): Tensor
RMSNorm.new(normalizedShape: Shape | number, eps: number?): RMSNorm
RMSNorm:forward(input: Tensor): Tensor

-- Conv2d: fields in_channels, out_channels, kernel_size, stride, padding, weight, bias?
Conv2d.new(
    in_channels: number, out_channels: number, kernel_size: number,
    stride: number?, padding: number?, useBias: boolean?
): Conv2d
Conv2d:forward(input: Tensor): Tensor

-- MultiheadAttention: fields embed_dim, num_heads, head_dim, causal, q_proj, k_proj, v_proj, out_proj
type KVCache = { len: number, maxLen: number, k: Tensor, v: Tensor }
MultiheadAttention.new(embed_dim: number, num_heads: number, causal: boolean?, useBias: boolean?): MultiheadAttention
MultiheadAttention:forward(input: Tensor, cache: KVCache?): Tensor

-- TransformerEncoderLayer: fields d_model, self_attn, linear1, linear2, norm1, norm2, dropout1, dropout2, activation
TransformerEncoderLayer.new(
    d_model: number, nhead: number, dim_feedforward: number?, dropout: number?, activation: string?
): TransformerEncoderLayer
TransformerEncoderLayer:forward(input: Tensor): Tensor

-- GPTBlock: same child fields as TransformerEncoderLayer, plus norm: "layer" | "rms" (default "layer";
-- norm1/norm2 are LayerNorm for "layer" and RMSNorm for "rms")
GPTBlock.new(d_model: number, nhead: number, dim_feedforward: number?, dropout: number?, norm: string?): GPTBlock
GPTBlock:forward(input: Tensor, cache: MultiheadAttention.KVCache?): Tensor

-- LSTM: fields input_size, hidden_size, w_ih, w_hh; state is { output: Tensor, h: Tensor, c: Tensor }
type LSTMState = { output: Tensor, h: Tensor, c: Tensor }
LSTM.new(input_size: number, hidden_size: number, useBias: boolean?): LSTM
LSTM:forward(input: Tensor, state: LSTMState?): LSTMState

-- Linear3d helper
Linear3d.Apply(proj: Module, x: Tensor): Tensor
```


## 6. `LewaTorch.Models`

All model objects are `Module` instances: they inherit the base methods, are callable as `model(input)`, and have `:forward(...)`. Each model class table has `__call = Module.__call`: `<Model>.__call(self: Module, input: Tensor): Tensor`.

### 6.1 `Models.ByteTokenizer`

```lua
ByteTokenizer.VocabSize = 256
ByteTokenizer.MaskId = 257
ByteTokenizer.Encode(text: string): Tensor       -- Int64 tensor, shape {1, T}, ids 1..256
ByteTokenizer.Decode(tokens: Tensor): string     -- accepts {1, T} or {T} tokens; skips ids outside 1..256
```

### 6.2 `Models.Language`

```lua
type BertOutput = { logits: Tensor, loss: Tensor? }
type LstmLmOutput = { logits: Tensor, loss: Tensor? }
type GPTOutput = { logits: Tensor, loss: Tensor? }

-- Language.Bert
Bert.new(vocab_size: number, block_size: number, n_layer: number, n_head: number, n_embd: number, dropout: number?, useBias: boolean?): Bert
Bert:forward(idx: Tensor, targets: Tensor?): BertOutput
Bert:evaluate(idx: Tensor, targets: Tensor): { loss: number, accuracy: number, perplexity: number, report: string }
Bert:eval_epoch(loader: DataLoader | (() -> DataBatch?)): { loss: number, accuracy: number, perplexity: number, batches: number, report: string }

-- Language.LstmLm
LstmLm.new(vocab_size: number, n_embd: number, n_hidden: number, n_layer: number?, dropout: number?): LstmLm
LstmLm:forward(idx: Tensor, targets: Tensor?): LstmLmOutput

-- Language.NanoGPT
-- checkpointEvery: number? (default 2; 0 disables; every k-th GPTBlock is checkpointed in cache-less grad-enabled forwards)
NanoGPT.new(vocab_size: number, block_size: number, n_layer: number, n_head: number, n_embd: number, dropout: number?, useBias: boolean?, checkpointEvery: number?): NanoGPT
NanoGPT:forward(idx: Tensor, targets: Tensor?, cache: KVCache?): GPTOutput
NanoGPT:generate(idx: Tensor, maxNew: number, opts: { temperature: number?, topK: number?, topP: number?, rng: (() -> number)?, stopId: number?, useCache: boolean?, rollingWindow: number?, cacheFingerprint: boolean? }?): Tensor
NanoGPT:fingerprint(perTensor: number?): number
NanoGPT:newKVCache(batch: number?, maxBytes: number?, opts: { fingerprint: boolean?, fingerprintPerTensor: number? }?): KVCache
NanoGPT:resetKVCache(cache: KVCache): KVCache
NanoGPT:greedyTokens(idx: Tensor, maxNew: number): Tensor
NanoGPT:training_scheduler(optimizer: Optimizer, totalSteps: number): Scheduler  -- WarmupCosineLR: warmup 5% of steps, eta_min 10% of peak lr
NanoGPT:train_step(idx: Tensor, targets: Tensor, optimizer: Optimizer, scheduler: Scheduler): GPTOutput  -- zero_grad, forward, backward, optimizer:step, scheduler:step
NanoGPT:evaluate(idx: Tensor, targets: Tensor): { loss: number, accuracy: number, perplexity: number, report: string }
NanoGPT:eval_epoch(loader: DataLoader | (() -> DataBatch?)): { loss: number, accuracy: number, perplexity: number, batches: number, report: string }
```

### 6.3 `Models.Vision`

```lua
type ConvAutoencoderOutput = { recon: Tensor, loss: Tensor }

-- Vision.ConvAutoencoder
ConvAutoencoder.new(in_chans: number, img_size: number, width1: number?, width2: number?): ConvAutoencoder
ConvAutoencoder:forward(input: Tensor): ConvAutoencoderOutput

-- Vision.SimpleCNN
SimpleCNN.new(in_chans: number, img_size: number, num_classes: number, hidden: number?): SimpleCNN
SimpleCNN:forward(input: Tensor): Tensor

-- Vision.ViT
ViT.new(img_size: number, patch_size: number, in_chans: number, num_classes: number, embed_dim: number, depth: number, nhead: number, mlp_dim: number?, dropout: number?): ViT
ViT:forward(input: Tensor): Tensor
```

### 6.4 `Models.Zoo`

```lua
type Preset = { [string]: number }
Zoo.Sizes: {string}                              -- { "500K", "1M", "3M", "5M", "10M" }
Zoo.Kinds(): { string }
Zoo.Get(kind: string, size: string): Preset
Zoo.PackName(kind: string, size: string): string
Zoo.AllNames(): { string }
Zoo.ParamCount(kind: string, cfg: Preset): number
```

`Zoo.Get(kind, size)` returns a config table shaped for that model's constructor. `Zoo.ParamCount(kind, cfg)` returns the parameter count for such a config.

### 6.5 `Models.Pretrained`

```lua
type PackSpec = {
    kind: string,
    config: { [string]: number },
    weights: { [string]: { shape: {number}, data: {number} } }?,
    hash: string,
    description: string?,
    quant: string?,
    tensors: { { name: string, shape: {number} } }?,
    chunks: { string }?,
}
Pretrained.HashStateDict(named: { [string]: Tensor }): string
Pretrained.HashOf(model: Module): string
Pretrained.Verify(model: Module, expectedHash: string): boolean
Pretrained.SaveSpec(model: Module, kind: string, config: { [string]: number }, description: string?): PackSpec
Pretrained.Load(name: string): Module
Pretrained.Spec(name: string): PackSpec
Pretrained.List(): {string}
Pretrained.Register(name: string, spec: PackSpec): ()
Pretrained.Unregister(name: string): ()
Pretrained.SetPretrainedFolder(folder: Instance?): ()
Pretrained.Clear(): ()
```


## 7. `LewaTorch.Data`

`DataBatch` is `{ inputs: Tensor, targets: Tensor? }`.

### 7.1 `Data.TensorDataset`

```lua
TensorDataset.new(inputs: Tensor, targets: Tensor?): TensorDataset
TensorDataset:len(): number
TensorDataset:batchRows(pos: {number}): DataBatch
```

### 7.2 `Data.Subset`

```lua
Subset.new(dataset: Dataset, indices: {number}): Subset
Subset:len(): number
Subset:batchRows(pos: {number}): DataBatch
Subset.Split(dataset: Dataset, fracs: {number}, seed: number?): {Subset}
```

`dataset` is a `Dataset` table with `:len()` and `:batchRows(pos: {number})` methods.

### 7.3 `Data.DataLoader`

```lua
DataLoader.new(dataset: Dataset, batch_size: number, opts: DataLoaderOptions?): DataLoader
DataLoader:num_batches(): number
DataLoader:batches(): () -> DataBatch?
```

`batches()` returns an iterator function. Each call returns one `DataBatch` and returns `nil` at the end of the epoch. Each call to `batches()` starts a new epoch.

### 7.4 `Data.Synthetic`

```lua
Synthetic.Blobs(n: number, dim: number?, classes: number?, std: number?, seed: number?): TensorDataset
Synthetic.NextToken(n: number, vocab: number, seqLen: number, seed: number?): TensorDataset
Synthetic.QuadImages(n: number, imgSize: number?, seed: number?): TensorDataset
```

All three return a `TensorDataset`.


## 8. `LewaTorch.Flow`

### 8.1 Registry functions (5)

```lua
Flow.New<T>(name: string, config: Types.FlowConfig<T>): Types.FlowInstance<T>
Flow.Get(name: string): FlowInstance<RuntimeValue>?
Flow.Exists(name: string): boolean
Flow.Destroy(name: string): ()
Flow.List(): {string}
```

`Flow.New<T>(name, config: FlowConfig<T>)` creates and registers a flow. `FlowConfig<T>` fields:

```lua
{
    elementConstructor: (num: number) -> T,
    elementToNumber: (obj: T) -> number,
    defaultValue: (() -> T)?,
    zero: T?,
    one: T?,
    differentiable: boolean?,
    metamethodAttempt: boolean?,
    operations: FlowOperations<T>?,   -- add, sub, mul, div, pow, neg, conj, normalize, dot, cross
    autograd: FlowAutograd<T>?,       -- backwardAdd, add, sub, mul, div, pow, neg
}
```

`FlowInput<T>` is `number | T | Tensor | FlowTensor<T> | {FlowInput<T>}`.

### 8.2 Flow instance fields and methods (2 fields, 7 methods)

A flow instance (returned by `Flow.New` or `Flow.Get`) has fields `name: string` and `config: FlowConfig<T>`. Call its methods with `:`:

```lua
flow:zeros(shape: Shape, requires_grad: boolean?): FlowTensor<T>
flow:ones(shape: Shape, requires_grad: boolean?): FlowTensor<T>
flow:full(shape: Shape, value: T | number, requires_grad: boolean?): FlowTensor<T>
flow:wrap(elements: {T}, shape: Shape): FlowTensor<T>
flow:tensor(t: Tensor): FlowTensor<T>
flow:new(data: FlowInput<T>, shape: Shape?, requires_grad: boolean?): FlowTensor<T>
flow:resolveOp(opName: string, a: T | number, b: (T | number)?): T | FlowTensor<T>
```

These 7 methods are also fields of the `LewaTorch.Flow` table. Pass the flow as the first argument: `Flow.zeros(flow, shape, requires_grad?)`, `Flow.ones(flow, shape, requires_grad?)`, `Flow.full(flow, shape, value, requires_grad?)`, `Flow.wrap(flow, elements, shape)`, `Flow.tensor(flow, t)`, `Flow.new(flow, data, shape?, requires_grad?)`, and `Flow.resolveOp(flow, opName, a, b?)`.

### 8.3 `FlowTensor<T>` methods (120 listed, 24 more delegated, 12 denied)

```lua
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

Notes on the FlowTensor surface:

- The 120 rows above combine the declared `Types.FlowTensorMethods<T>` interface with explicit runtime methods. Of these, 71 are defined directly on `FlowTensor`; the rest are delegated to `Tensor` methods.
- 24 more `Tensor` methods are callable through `FlowTensor.__index` delegation, although they are not in the list above: `argsort`, `bincount`, `cumprod`, `elemOffset`, `flip`, `frac`, `getByteSize`, `index_add`, `kthvalue`, `log10`, `log1p`, `log2`, `log_softmax`, `median`, `numBytes`, `pdist`, `release_grad`, `repeat_interleave`, `scatter_add`, `sort`, `tan`, `to`, `to_nested_table`, and `topk`.
- Delegated methods run through `Flow.Interop.DelegateMethod`. They use a finite-difference backward pass when there is no explicit autograd rule, and they return only the first result for multi-return methods: `topk`, `sort`, `kthvalue`, and `median` return values only (the indices are dropped).
- 12 names are denied stubs that raise `"FlowTensor.<name> is not supported; operate on .tensor explicitly"`: `destroy`, `backward_async`, `set_config`, `get_config`, `compile`, `in_place`, `scatter_`, `map_`, `log_`, `log2_`, `log10_`, and `log1p_`.
- Reductions `sum`, `mean`, `var`, `std`, `max`, `min`, `argmax`, and `argmin` accept one dimension or a list of dimensions.
- `all()`, `any()`, and `norm()` take no arguments at runtime.
- `backward()` ignores any argument and always starts from a gradient of ones. The declared `incoming: Tensor?` parameter is not read.

Operators:

```lua
a + b      -- (a: FlowTensor<T>, b: FlowTensor<T> | number) -> FlowTensor<T>
a - b      -- same types as +
a * b      -- same types as +
a / b      -- same types as +
-a         -- (a: FlowTensor<T>) -> FlowTensor<T>
a ^ b      -- (a: FlowTensor<T>, b: number) -> FlowTensor<T>
#a         -- (a: FlowTensor<T>) -> number
tostring(a)-- (a: FlowTensor<T>) -> string
```

Fields: `shape: Shape`, `strides: {number}`, `numel: number`, `ndim: number`, `dtype: DType`, `device: Device`, `offset: number`, `requires_grad: boolean`, `grad: FlowTensor<T>?`, `elements: {T}`, `tensor: Tensor`, `parents: {FlowTensor<T>}`, `_op: string`, `_kind: string`.


## 9. `LewaTorch.IO`

```lua
type IOEntry = { name: string, tensor: Tensor }
type IOValue = string | number | boolean | {number} | {string} | {boolean}
type IOImport = { entries: {IOEntry}, metadata: {[string]: IOValue} }

-- IO.GGUF
type GGUFEntry = IOEntry
type GGUFExportConfig = { version: number?, metadata: {[string]: string | number | boolean}?, allowUpcast: boolean? }
type GGUFImport = IOImport
GGUF.Export(entries: {GGUFEntry}, config: GGUFExportConfig?): string
GGUF.Import(blob: string): GGUFImport

-- IO.ONNX (reserved; both functions raise "not implemented yet")
type ONNXExportConfig = { opset: number? }
ONNX.Export(entries: {IOEntry}, config: ONNXExportConfig?): string
ONNX.Import(blob: string): IOImport
```


## 10. `LewaTorch.Utils`

### 10.1 `Utils.Debug.Benchmark` (2 functions)

```lua
Benchmark.TimeIt(iters: number, fn: () -> (), warmup: number?): Types.BenchmarkStats
Benchmark.Compare(aName: string, fnA: () -> (), bName: string, fnB: () -> (), iters: number?): Types.BenchmarkComparison
```

`BenchmarkStats` is `{ iters, warmup, total, mean, min, max }` (all numbers).
`BenchmarkComparison` is `{ a: BenchmarkStats, b: BenchmarkStats, speedup: number, faster: string }`.

### 10.2 `Utils.Memory.BitRange` (12 functions)

```lua
BitRange.Get(dtype: DType): BitRangeResult
BitRange.ListAll(): {[DType]: BitRangeResult}
BitRange.ListAllSorted(): {{
    dtype: DType, label: string, min: number, max: number, bits: number,
    signed: boolean, isFloat: boolean, isInteger: boolean, isBoolean: boolean,
}}
BitRange.Min(dtype: DType): number
BitRange.Max(dtype: DType): number
BitRange.Bits(dtype: DType): number
BitRange.IsSigned(dtype: DType): boolean
BitRange.IsFloat(dtype: DType): boolean
BitRange.IsInteger(dtype: DType): boolean
BitRange.IsBoolean(dtype: DType): boolean
BitRange.Clamp(value: number, dtype: DType): number
BitRange.CanRepresent(value: number, dtype: DType): boolean
```

`BitRange.Get` returns a `BitRangeResult` (see section 3.2). All functions are pure information lookups and cache their results.

### 10.3 `Utils.Memory.SizeString` (4 functions)

```lua
SizeString.Format(bytes: number, decimals: number?): string
SizeString.Tensor(tensor: Tensor, decimals: number?): string
SizeString.ShapeAndSize(tensor: Tensor, decimals: number?): string
SizeString.ByElements(numel: number, byteSize: number, decimals: number?): string
```

`decimals` defaults to 2. `Format` uses units B, KB, MB, GB, TB, PB, EB, ZB, YB.

### 10.4 `Utils.Parallel.SuggestWorkers` (1 function)

```lua
SuggestWorkers.Suggest(numel: number, opts: Types.SuggestWorkersOptions?): number
```

`opts` is `SuggestWorkersOptions = { maxWorkers: number?, minElementsPerWorker: number? }`.


## 11. `LewaTorch.debug`

```lua
debug.trimMemory(): {
    beforeKB: number,
    afterKB: number,
    droppedKernels: number,
    droppedTensors: number,
    droppedPlans: number,
}

debug.resetStats(): { [string]: boolean }

debug.memoryReport(): {
    gcinfoKB: number,
    gemmStats: { directRows: number, tableRows: number, genericRows: number }?,
    liveTensors: { count: number, bytes: number }?,
}

debug.STAT_KEYS: { string }
```


## 12. `LewaTorch.special`

Unary and binary special functions. Each unary function accepts a scalar tensor or number and returns a Tensor of the same shape. Root aliases exist for `erf`, `erfc`, `erfinv`, `lgamma`, `gammaln`, `digamma`, `polygamma`, `i0`, `i1`, `sinc`, `logit`, `expit`, `xlogy`, `entr`, `ndtr`, `ndtri`.

```lua
LewaTorch.special.erf(x: Tensor | number): Tensor
LewaTorch.special.erfc(x: Tensor | number): Tensor
LewaTorch.special.erfinv(x: Tensor | number): Tensor
LewaTorch.special.lgamma(x: Tensor | number): Tensor
LewaTorch.special.gammaln(x: Tensor | number): Tensor   -- alias of lgamma
LewaTorch.special.digamma(x: Tensor | number): Tensor
LewaTorch.special.polygamma(n: number, x: Tensor | number): Tensor
LewaTorch.special.i0(x: Tensor | number): Tensor
LewaTorch.special.i1(x: Tensor | number): Tensor
LewaTorch.special.sinc(x: Tensor | number): Tensor
LewaTorch.special.logit(x: Tensor, eps: number?): Tensor
LewaTorch.special.expit(x: Tensor): Tensor
LewaTorch.special.xlogy(x: Tensor, y: Tensor): Tensor
LewaTorch.special.entr(x: Tensor | number): Tensor
LewaTorch.special.ndtr(x: Tensor | number): Tensor
LewaTorch.special.ndtri(p: Tensor | number): Tensor
LewaTorch.special.softplus(x: Tensor, beta: number?, threshold: number?): Tensor
LewaTorch.special.psi = digamma
LewaTorch.special.erfcx(x): Tensor
LewaTorch.special.log_ndtr(x): Tensor
LewaTorch.special.xlog1py(x, y): Tensor
LewaTorch.special.zeta(s): Tensor
LewaTorch.special.log1p(x: Tensor): Tensor
LewaTorch.special.expm1(x: Tensor): Tensor
```

## 13. `LewaTorch.fft` and `LewaTorch.signal`

Complex outputs are pairs `{ real: Tensor, imag: Tensor }`. Dims are 1-based like Tensor dims. Root aliases exist for all FFT functions and signal window/STFT functions. `fft.fft` and `fft.ifft` accept real or complex inputs with autograd; `fft.rfft`/`irfft` also support autograd. Other FFT routines refuse requires-grad inputs by name.

```lua
LewaTorch.fft.fft(input: Tensor, n: number?, dim: number?, norm: string?): Complex
LewaTorch.fft.ifft(input: Tensor, n: number?, dim: number?, norm: string?): Complex
LewaTorch.fft.fft2(input: Tensor, s: {number}?, dim: {number}?, norm: string?): Complex
LewaTorch.fft.ifft2(input: Tensor, s: {number}?, dim: {number}?, norm: string?): Complex
LewaTorch.fft.fftn(input: Tensor, s: {number}?, dim: {number}?, norm: string?): Complex
LewaTorch.fft.ifftn(input: Tensor, s: {number}?, dim: {number}?, norm: string?): Complex
LewaTorch.fft.rfft(input: Tensor, n: number?, dim: number?, norm: string?): Complex
LewaTorch.fft.irfft(input: Tensor, n: number?, dim: number?, norm: string?): Tensor
LewaTorch.fft.rfft2(input: Tensor, s: {number}?, dim: number | {number}?, norm: string?): Complex
LewaTorch.fft.irfft2(input: Complex | Tensor, s: {number}?, dim: number | {number}?, norm: string?): Tensor
LewaTorch.fft.rfftn(input: Tensor, s: {number}?, dim: {number}?, norm: string?): Complex
LewaTorch.fft.irfftn(input: Tensor, s: {number}?, dim: {number}?, norm: string?): Tensor
LewaTorch.fft.hfft(input: Tensor, n: number?, dim: number?, norm: string?): Tensor
LewaTorch.fft.ihfft(input: Tensor, n: number?, dim: number?, norm: string?): Complex
LewaTorch.fft.fftshift(input: Tensor | Complex, dim: number | {number}?): Tensor | Complex
LewaTorch.fft.ifftshift(input: Tensor | Complex, dim: number | {number}?): Tensor | Complex
LewaTorch.fft.fftfreq(n: number, d: number?, dtype: DTypeSpec?): Tensor
LewaTorch.fft.rfftfreq(n: number, d: number?, dtype: DTypeSpec?): Tensor
LewaTorch.fft.isComplex(z: ComplexTensor | Tensor | number | { number }): boolean     -- true for a { real, imag } complex pair

LewaTorch.signal.hann_window(window_length: number, periodic: boolean?, dtype: DTypeSpec?): Tensor
LewaTorch.signal.hamming_window(window_length: number, periodic: boolean?, alpha: number?, beta: number?, dtype: DTypeSpec?): Tensor
LewaTorch.signal.blackman_window(window_length: number, periodic: boolean?, dtype: DTypeSpec?): Tensor
LewaTorch.signal.bartlett_window(window_length: number, periodic: boolean?, dtype: DTypeSpec?): Tensor
LewaTorch.signal.kaiser_window(window_length: number, periodic: boolean?, beta: number?, dtype: DTypeSpec?): Tensor
LewaTorch.signal.stft(input: Tensor, n_fft: number, hop_length: number?, win_length: number?, window: Tensor?, center: boolean?, pad_mode: string?, normalized: boolean?, onesided: boolean?, return_complex: boolean?): Complex
LewaTorch.signal.istft(input: Complex, n_fft: number, hop_length: number?, win_length: number?, window: Tensor?, center: boolean?, length: number?, normalized: boolean?, onesided: boolean?): Tensor
LewaTorch.signal.windows.hann/hamming/blackman/bartlett/kaiser(...)  -- aliases of the matching *_window functions
```

## 14. `LewaTorch.linalg`

Dense linear algebra on 1-D vectors and 2-D matrices. Routines return Tensor values in Float32, or Float64 when the input is Float64. Root aliases exist for every function.

```lua
LewaTorch.linalg.det(A): Tensor
LewaTorch.linalg.slogdet(A): (Tensor, Tensor)
LewaTorch.linalg.logdet(A): Tensor
LewaTorch.linalg.inverse(A): Tensor
LewaTorch.linalg.cholesky(A, upper: boolean?): Tensor
LewaTorch.linalg.cholesky_inverse(L, upper: boolean?): Tensor
LewaTorch.linalg.cholesky_solve(B, L, upper: boolean?): Tensor
LewaTorch.linalg.lu(A): (Tensor, Tensor, Tensor)
LewaTorch.linalg.lu_factor(A): (Tensor, Tensor)
LewaTorch.linalg.lu_solve(B, LU, pivots): Tensor
LewaTorch.linalg.lu_unpack(LU, pivots, unpack_data: boolean?, unpack_pivots: boolean?): (Tensor, Tensor, Tensor)
LewaTorch.linalg.qr(A): (Tensor, Tensor)
LewaTorch.linalg.svd(A): (Tensor, Tensor, Tensor)
LewaTorch.linalg.svdvals(A): Tensor
LewaTorch.linalg.eigh(A): (Tensor, Tensor)
LewaTorch.linalg.eigvalsh(A): Tensor
LewaTorch.linalg.eig(A): (Tensor, Tensor)
LewaTorch.linalg.eigvals(A): Tensor
LewaTorch.linalg.solve(A, B, left: boolean?): Tensor
LewaTorch.linalg.triangular_solve(B, A, upper: boolean?, transpose: boolean?, unitriangular: boolean?): (Tensor, Tensor)

`linalg.solve` (matrix or vector B), `linalg.cholesky` (lower-triangle read; `upper=true` transposes upstream grad), `linalg.inv`/`inverse`, `linalg.det`, `linalg.logdet`, `linalg.slogdet`, and `linalg.vector_norm` supported paths take part in autograd. Most other `linalg` routines refuse requires-grad inputs by name.
LewaTorch.linalg.pinverse(A, rcond: number?): Tensor
LewaTorch.linalg.lstsq(A, B, rcond: number?, driver: string?): (Tensor, Tensor, number, Tensor)
LewaTorch.linalg.matrix_rank(A, tol: number?): number
LewaTorch.linalg.matrix_power(A, n: number): Tensor
LewaTorch.linalg.matrix_exp(A): Tensor
LewaTorch.linalg.cond(A: Tensor, p: number | string?): Tensor
LewaTorch.linalg.vector_norm(x: Tensor, ord: number | string?, dim: number?, keepdim: boolean?): Tensor
LewaTorch.linalg.matrix_norm(A: Tensor, ord: number | string?, dim: number | {number}?, keepdim: boolean?): Tensor
LewaTorch.linalg.norm(A: Tensor, ord: number | string?, dim: number | {number}?, keepdim: boolean?): Tensor
LewaTorch.linalg.tensordot(a: Tensor, b: Tensor, dims: number | {number} | {{number}}?, out_dims: number | {number}?): Tensor
LewaTorch.linalg.inner(a, b): Tensor
LewaTorch.linalg.ger(a, b): Tensor
LewaTorch.linalg.addr(A, a, b, beta: number?, alpha: number?): Tensor
LewaTorch.linalg.addbmm(A, batch1, batch2, beta: number?, alpha: number?): Tensor
LewaTorch.linalg.baddbmm(A, batch1, batch2, beta: number?, alpha: number?): Tensor
LewaTorch.linalg.addcmul(A, a, b, value: number?): Tensor
LewaTorch.linalg.addcdiv(A, a, b, value: number?): Tensor
LewaTorch.linalg.addmv(A, mat, vec, beta: number?, alpha: number?): Tensor
LewaTorch.linalg.chain_matmul(...): Tensor
LewaTorch.linalg.vander(x, N: number?, increasing: boolean?): Tensor
LewaTorch.linalg.cov(x, rowvar: boolean?): Tensor
LewaTorch.linalg.corrcoef(x, rowvar: boolean?): Tensor
LewaTorch.linalg.nuclear_norm(A): Tensor
LewaTorch.linalg.diag(input, diagonal: number?): Tensor
LewaTorch.linalg.diag_embed(input, offset: number?): Tensor
LewaTorch.linalg.diagonal(input, offset: number?, dim1: number?, dim2: number?): Tensor
LewaTorch.linalg.trace(input): Tensor
LewaTorch.linalg.inv(A): Tensor                 -- alias of inverse
LewaTorch.linalg.cross(a, b, dim: number?): Tensor
LewaTorch.linalg.multi_dot(tensors: {Tensor}): Tensor
```

## 15. `LewaTorch.random`

Uses the Luau `math.random` generator; `manual_seed` calls `math.randomseed`. Root aliases exist for `manual_seed`, `initial_seed`, `get_rng_state`, `set_rng_state`, `randperm`, `bernoulli`, `multinomial`, `normal`, `uniform`, `exponential`, `cauchy`, `geometric`, `log_normal`, `random_`.

```lua
LewaTorch.random.manual_seed(seed: number)
LewaTorch.random.seed(): number
LewaTorch.random.initial_seed(): number
LewaTorch.random.get_rng_state(): number
LewaTorch.random.set_rng_state(v: number)
LewaTorch.random.rand(shape: {number}, opts: { dtype: DTypeSpec?, device: Device? }?): Tensor
LewaTorch.random.randn(shape: {number}, opts: { dtype: DTypeSpec?, device: Device? }?): Tensor
LewaTorch.random.randint(high: number, shape: {number}?, opts: { dtype: DTypeSpec?, device: Device? }?): Tensor
LewaTorch.random.randint(low: number, high: number, shape: {number}?, opts: { dtype: DTypeSpec?, device: Device? }?): Tensor
LewaTorch.random.randperm(n: number, dtype: DTypeSpec?): Tensor
LewaTorch.random.bernoulli(p: Tensor | number, shape: {number}?): Tensor
LewaTorch.random.multinomial(n: number, probs: Tensor | {number}, replacement: boolean?): Tensor
LewaTorch.random.normal(mean: Tensor | number, std: Tensor | number, shape: {number}?): Tensor
LewaTorch.random.uniform(low: number?, high: number?, shape: {number}?): Tensor
LewaTorch.random.exponential(rate: number?, shape: {number}?): Tensor
LewaTorch.random.cauchy(median: number?, scale: number?, shape: {number}?): Tensor
LewaTorch.random.geometric(p: number, shape: {number}?): Tensor
LewaTorch.random.log_normal(mean: number?, std: number?, shape: {number}?): Tensor
LewaTorch.random.random_(tensor: Tensor): Tensor
```

## 16. New root helpers, initializers, optimizers, modules, and data

### 16.1 Root helpers from `Extra`

New root fields when absent (existing names are kept): `zeros_like`, `ones_like`, `full_like`, `empty_like`, `rand_like`, `randn_like`, `randint_like`, `logspace`, `range`, `as_tensor`, `scalar_tensor`, `empty`, `empty_strided`, `clamp`, `maximum`, `minimum`, `where`, `isclose`, `equal`, `nan_to_num`, `aminmax`, `count_nonzero`, `nanmean`, `nansum`, `topk`, `sort`, `quantile`, `tensor_split`, `tile`, `roll`, `rot90`, `diagonal`, `diag`, `diag_embed`, `movedim`, `moveaxis`, `numel`, `is_nonzero`, `result_type`, `promote_types`, `can_cast`, `is_floating_point`, `is_complex`, `is_signed`, `get_default_dtype`, `set_default_dtype`, `finfo`, `iinfo`, `set_printoptions`, `get_printoptions`, `inference_mode`, `manual_seed`, `save`, `load`, `addcmul`, `addcdiv`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `bitwise_left_shift`, `bitwise_right_shift`, `lerp`, `frac`, `square`, `nan_to_num`, `signbit`, `logical_not`, aliases such as `abs`, `all`, `allclose`, `amax`, `amin`, `any`, `argmax`, `argmin`, `argsort`, `asarray`, `atleast_1d/2d/3d`, `broadcast_to`, `cat`, `chunk`, `clip`, `clone`, `column_stack`, `concat`, `concatenate`, `contiguous`, `cos`, `cumprod`, `cumsum`, `detach`, `dsplit`, `dstack`, `eq`, `exp`, `expand_as`, `flatten`, `flip`, `floor`, `from_numpy`, `ge`, `gt`, `hsplit`, `hstack`, `kthvalue`, `le`, `log`, `log10`, `log1p`, `log2`, `log_softmax`, `logsumexp`, `lt`, `max`, `mean`, `median`, `min`, `narrow`, `ne`, `neg`, `norm`, `permute`, `prod`, `ravel`, `reciprocal`, `relu`, `reshape`, `round`, `row_stack`, `select`, `sigmoid`, `sign`, `sin`, `softmax`, `softplus`, `split`, `sqrt`, `squeeze`, `stack`, `std`, `swapaxes`, `swapdims`, `t`, `tan`, `tanh`, `transpose`, `tril`, `triu`, `true_divide`, `unbind`, `unsqueeze`, `var`, `view`, `vsplit`, `vstack`, `where`, `zeros_like`.

**Root-level PyTorch wrappers (174gp):** 63 names reachable at root as thin forwarders to the existing implementation. Tensor-method wrappers: `bincount`, `bmm`, `cdist`, `gather`, `index_add`, `index_select`, `masked_fill`, `masked_select`, `mv`, `pdist`, `repeat_interleave`, `scatter_add`. `NN.Functional` wrappers: `adaptive_avg_pool1d`, `adaptive_max_pool1d`, `addmm`, `alpha_dropout`, `avg_pool1d`, `bilinear`, `binary_cross_entropy_with_logits`, `celu`, `conv1d`, `conv2d`, `conv3d`, `conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d`, `cosine_embedding_loss`, `cosine_similarity`, `ctc_loss`, `dot`, `dropout`, `embedding`, `feature_alpha_dropout`, `group_norm`, `hinge_embedding_loss`, `kl_div`, `kron`, `layer_norm`, `margin_ranking_loss`, `matmul`, `max_pool1d`, `max_pool2d`, `max_pool3d`, `mm`, `outer`, `pairwise_distance`, `poisson_nll_loss`, `prelu`, `rms_norm`, `rrelu`, `selu`, `triplet_margin_loss`, `vdot` (`layer_norm`/`rms_norm` take the normalized shape as a Lua table, e.g. `{3}`). `histogram(values, bins?, min?, max?)` forwards to `NN.Metrics.histogram`. `bincount(input, weights?, minlength?)` accepts a PyTorch weights tensor (or the older `bincount(input, minlength)` shorthand); task 229. Root aliases added: `rfft2`, `irfft2`, `zeta`, `erfcx`, `log_ndtr`, `xlog1py`, `psi`, `get_rng_state`, `set_rng_state`.

`LewaTorch.save(value: SerializedValue, path: string?) -> buffer?` encodes numbers, booleans, strings, tables, and Tensors into a portable `"LTS1"` buffer. `LewaTorch.load(source: buffer | string) -> SerializedValue` decodes it. When `save` gets a path string the buffer is kept in an in-memory store for `load(path)` in the same session.

### 16.2 `LewaTorch.NN.init` (15 functions)

```lua
NN.init.calculate_gain(nonlinearity: string, param: number?): number
NN.init.uniform_(tensor, a: number?, b: number?)
NN.init.normal_(tensor, mean: number?, std: number?)
NN.init.constant_(tensor, val: number)
NN.init.ones_(tensor)
NN.init.zeros_(tensor)
NN.init.eye_(tensor)
NN.init.dirac_(tensor, groups: number?)
NN.init.xavier_uniform_(tensor, gain: number?)
NN.init.xavier_normal_(tensor, gain: number?)
NN.init.kaiming_uniform_(tensor, a: number?, mode: string?, nonlinearity: string?)
NN.init.kaiming_normal_(tensor, a: number?, mode: string?, nonlinearity: string?)
NN.init.orthogonal_(tensor, gain: number?)
NN.init.sparse_(tensor, sparsity: number, std: number?)
NN.init.trunc_normal_(tensor, mean: number, std: number, a: number, b: number)
```

### 16.3 `LewaTorch.NN.Optimizers` additions and `lr_scheduler`

New optimizer constructors: `RMSprop`, `Adagrad`, `Adadelta`, `Adamax`, `ASGD`, `LBFGS`, `Rprop`, `NAdam`, `RAdam`, `SparseAdam`. Each returns an optimizer object with `step`, `zero_grad`, `get_lr`, `set_lr`, `state_dict`, `load_state_dict`. `LBFGS` takes `step(closure)` where `closure()` zeroes grads, computes and backpropagates the loss, and returns it.

New scheduler constructors: `MultiStepLR(opt, { milestones, gamma })`, `OneCycleLR(opt, { max_lr, total_steps, pct_start, div_factor, final_div_factor })`, `CosineAnnealingWarmRestarts(opt, { T_0, T_mult, eta_min })`, `LambdaLR(opt, lr_lambda)`, `MultiplicativeLR(opt, lr_lambda)`, `ConstantLR(opt, { factor, total_iters })`, `LinearLR(opt, { start_factor, end_factor, total_iters })`, `SequentialLR(opt, schedulers, milestones)`, `ChainedScheduler(schedulers)`, `CyclicLR(opt, { base_lr, max_lr, step_size_up, step_size_down, mode })`. Schedulers expose `step`, `get_lr`, `state_dict`, `load_state_dict`. `NN.Optimizers.lr_scheduler` lists constructors whose names contain `LR` plus `ReduceLROnPlateau` and `ChainedScheduler`.

### 16.4 `LewaTorch.Modules` additions

Container/utility classes: `Identity`, `Flatten`, `Unflatten`, `ModuleList` (`append`, `extend`, `get`), `ModuleDict` (`set`, `get`, `keys`, `items`), `ParameterList` (`append`, `extend`, `get`), `ParameterDict` (`set`, `get`, `keys`), `Parameter`.

Layers: `Conv1d`, `Conv3d`, `ConvTranspose2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `BatchNorm1d`, `BatchNorm2d`, `GroupNorm`, `InstanceNorm2d`, `Dropout1d`, `Dropout2d`, `Dropout3d`, `EmbeddingBag`, `Bilinear`, `RNN`, `GRU`.

BatchNorm1d.new(num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?): BatchNorm1d
BatchNorm1d:forward(input: Tensor): Tensor  -- 2-D [N,C] or 3-D [N,C,L]
BatchNorm2d.new(num_features: number, eps: number?, momentum: number?, affine: boolean?, track_running_stats: boolean?): BatchNorm2d
BatchNorm2d:forward(input: Tensor): Tensor  -- 4-D [N,C,H,W]; running_mean/running_var/num_batches_tracked buffers
-- train(): batch stats + unbiased-var running update at momentum; eval(): stored running stats, buffers unchanged (task 212)

Activations and padding: `PReLU`, `RReLU`, `CELU`, `SELU`, `Hardtanh`, `Hardsigmoid`, `Hardswish`, `Mish`, `Softsign`, `LogSigmoid`, `GLU`, `LogSoftmax`, `ZeroPad2d`, `ConstantPad1d`, `ConstantPad2d`, `ConstantPad3d`, `ReflectionPad1d`, `ReflectionPad2d`, `ReflectionPad3d`, `ReplicationPad1d`, `ReplicationPad2d`, `ReplicationPad3d`, `CircularPad1d`, `CircularPad2d`, `CircularPad3d`.

`EmbeddingBag` token ids are 1-based integer positions; its `offsets` follow PyTorch and are 0-based start positions. `RNN` and `GRU` default to LewaTorch's `[batch, time, features]` input unless `batch_first == false`.

### 16.5 `LewaTorch.Data` additions

```lua
Data.random_split(dataset, lengths: {number}, seed: number?): {TensorDataset}
Data.default_collate(batch: { RuntimeValue }): RuntimeValue
Data.ConcatDataset(datasets: { Dataset })        -- :len(), :batchRows(), #
Data.IterableDataset(...)                         -- :iter(), :len(), :rows()
Data.Sampler(...)                                 -- :len(), :iter()
Data.SequentialSampler(...)                       -- :len(), :iter(), :indices()
Data.RandomSampler(...)                           -- :len(), :iter(), :indices()
Data.BatchSampler(sampler, batch_size, drop_last?) -- :len(), :iter()
```


### 16.6 Root math, comparison, bitwise, and runtime helpers

These root fields come from `Extra.static`. Unary math takes a `Tensor` and returns a `Tensor` of the same shape (with an autograd rule where one exists). Binary math broadcasts a `Tensor` with a `Tensor` or a scalar number.

```lua
-- Unary math
LewaTorch.acos(x: Tensor): Tensor
LewaTorch.acosh(x: Tensor): Tensor
LewaTorch.asin(x: Tensor): Tensor
LewaTorch.asinh(x: Tensor): Tensor
LewaTorch.atan(x: Tensor): Tensor
LewaTorch.atanh(x: Tensor): Tensor
LewaTorch.cosh(x: Tensor): Tensor
LewaTorch.sinh(x: Tensor): Tensor
LewaTorch.exp2(x: Tensor): Tensor
LewaTorch.rsqrt(x: Tensor): Tensor
LewaTorch.trunc(x: Tensor): Tensor

-- Binary math and comparison
LewaTorch.atan2(y: Tensor, x: Tensor | number): Tensor
LewaTorch.hypot(a: Tensor, b: Tensor | number): Tensor
LewaTorch.logaddexp(a: Tensor, b: Tensor | number): Tensor
LewaTorch.logaddexp2(a: Tensor, b: Tensor | number): Tensor
LewaTorch.fmax(a: Tensor, b: Tensor | number): Tensor
LewaTorch.fmin(a: Tensor, b: Tensor | number): Tensor
LewaTorch.fmod(a: Tensor, b: Tensor | number): Tensor
LewaTorch.remainder(a: Tensor, b: Tensor | number): Tensor
LewaTorch.copysign(a: Tensor, b: Tensor | number): Tensor
LewaTorch.nextafter(a: Tensor, b: Tensor | number): Tensor
LewaTorch.floor_divide(a: Tensor, b: Tensor | number): Tensor
LewaTorch.maximum_tensor(a: Tensor, b: Tensor | number): Tensor  -- elementwise maximum
LewaTorch.clamp_min(input: Tensor, minV: Tensor | number): Tensor
LewaTorch.clamp_max(input: Tensor, maxV: Tensor | number): Tensor

-- Logical and bitwise helpers
LewaTorch.logical_and(a: Tensor, b: Tensor | number): Tensor
LewaTorch.logical_or(a: Tensor, b: Tensor | number): Tensor
LewaTorch.logical_xor(a: Tensor, b: Tensor | number): Tensor

-- Shape and repeat helpers
LewaTorch.atleast_2d(...: Tensor): Tensor...   -- one Tensor returns one; several return several
LewaTorch.atleast_3d(...: Tensor): Tensor...
LewaTorch.repeat(input: Tensor, dims: number | {number}): Tensor  -- alias of tile

-- Dtype, thread, and runtime compatibility helpers
LewaTorch.is_conj(input: Tensor): boolean             -- always false; no complex dtype
LewaTorch.is_neg(input: Tensor): boolean              -- always false
LewaTorch.is_inference_mode_enabled(): boolean        -- true when grad is disabled
LewaTorch.get_num_threads(): number                   -- always 1
LewaTorch.set_num_threads(n: number): ()              -- requires n >= 1; no-op
LewaTorch.get_num_interop_threads(): number           -- always 1
LewaTorch.set_num_interop_threads(n: number): ()      -- requires n >= 1; no-op
LewaTorch.use_deterministic_algorithms(flag: boolean, warn_only: boolean?): ()  -- no-op
LewaTorch.are_deterministic_algorithms_enabled(): boolean                   -- always false
LewaTorch.set_flush_denormal(flag: boolean): boolean  -- no-op; returns true
LewaTorch.get_flush_denormal(): boolean               -- always false
```

### 16.7 Task 800 namespaces and type surface

- `LewaTorch.distributions`, `LewaTorch.constraints`, `LewaTorch.transforms`.
- `LewaTorch.autograd`: `grad`, `backward`, `Function`, `gradcheck`, `detect_anomaly`.
- `LewaTorch.amp`: `GradScaler`.
- `LewaTorch.func`: `grad`, `value_and_grad`, `grad_and_value`, `jacrev`, `hessian`, `vmap`, `functional_call`.
- `LewaTorch.testing`: `assert_close`, `assert_equal`.
- Root helpers attached by `RootExtra.luau` (for example `index_put`, `index_copy`, `index_fill`, `masked_scatter`, `take`, `take_along_dim`, `as_strided`, `fliplr`, `flipud`, `unflatten`) are declared in `Types.RootExtraAPI`; every Tensor method, including `bincount` and `["repeat"]`, is declared in `Types.Tensor`.
- `LewaTorch.Diagnostics` exposes `Metrics`, `Timing`, `Watch`, `watch`, `records`, `summary` and `reset`; the root wrapper return type declares it with the other root tables.
- `Modules.CTCLoss` honors `reduction` (`mean`/`sum`/`none`) and `zero_infinity`; `TripletMarginLoss` honors `swap`, `eps` and `reduction=none`; `CosineEmbeddingLoss` accepts an options table and `reduction=none`; `MultiLabelSoftMarginLoss` applies `class_weight`.

### Documentation notes

- `quantile(input, q, dim?, keepdim?)` accepts scalar or table/tensor `q` in [0, 1]; `dim` reduces one axis and `keepdim` keeps it as size 1.
- `where(condition)` returns Int64 coordinates with shape `{N, ndim}`; `where(condition, input, other)` broadcasts.
- `special.erfcx`, `special.log_ndtr`, `special.xlog1py`, `special.zeta` (real `s > 1`), and `special.psi` alias `digamma` are available.
- `signal.windows` holds `hann`, `hamming`, `blackman`, `bartlett`, and `kaiser` aliases.
- Autograd works for `fft.rfft`/`fft.irfft` (complex `{ real, imag }` pair), `fft.fft`/`fft.ifft`/`fft.fftshift`/`fft.ifftshift`/`fft.fftn`/`fft.ifftn`/`fft.fft2`/`fft.ifft2`/`fft.hfft`/`fft.ihfft`, `linalg.solve`/`linalg.cholesky`/`linalg.ger`/`linalg.addr`/`linalg.vander`/`linalg.diag`/`linalg.diag_embed`/`linalg.diagonal`/`linalg.trace`, `linalg.vector_norm` with `ord=0`, `linalg.inv`/`inverse`, `linalg.det`/`logdet`/`slogdet`, and the elementwise `special` routines including `special.zeta`. Extra routines without a backward rule throw `backward is not implemented for requires_grad inputs` instead of returning a detached tensor.
