# LewaTorch Flow — the complete guide

Flow gives LewaTorch tensors whose **elements are your own type**. A normal LewaTorch tensor
holds numbers. A Flow tensor holds anything you can describe: complex numbers, 3-D
vectors, dual numbers, fixed-point values, mini-batches of structs, or values from an
algebra that is not normal arithmetic (max-plus, min-plus, boolean rings, quantized
integers).

Flow keeps the whole tensor API — shape, broadcasting, matmul, reductions,
autograd — and asks you only two questions:

1. How do I build an element from a number?
2. How do I read a number back out of an element?

Everything else has a default, and every default can be replaced.

This guide is written from the landed source: `LewaTorch/Flow/Flow.luau`,
`LewaTorch/Flow/FlowTensor.luau`, `LewaTorch/Flow/Interop.luau`, and the type definitions in
`LewaTorch/Types.luau`. Every example below was run against a fresh copy of the module before
this file was written.

---

## 1. What Flow is, in one paragraph

`LewaTorch.Flow` is a **registry** of named *flow definitions*. A definition holds a
**config table** (your element type) and gives you constructors. The constructors return
**FlowTensors**. A FlowTensor owns a flat array of your elements — that array is the
truth — plus a lazily built numeric tensor that is used for printing, interop and the
main LewaTorch autograd graph. Ops on FlowTensors run on the element array (your code), and
`backward()` walks the FlowTensor graph with element-level gradient rules.

---

## 2. Where it lives

```lua
local LewaTorch = require(workspace.LewaTorch)
local Flow = LewaTorch.Flow          -- the module
```

`LewaTorch.Flow` exposes: `New`, `Get`, `Exists`, `Destroy`, `List`.

A flow **instance** exposes: `new`, `zeros`, `ones`, `full`, `wrap`, `tensor`,
`resolveOp`.

Inside a place module you can also do:

```lua
local Flow = require(script.Parent.Flow.Flow)
```

---

## 3. Quick start

```lua
local LewaTorch = require(workspace.LewaTorch)
local Flow = LewaTorch.Flow

local F = Flow.New("numbers", {
    elementConstructor = function(n) return n end,
    elementToNumber    = function(x) return x end,
})

local a = F:new({ { 1, 2 }, { 3, 4 } }, nil, true)   -- 2x2, needs grad
local b = F:new(2, { 2, 2 })                          -- 2x2 filled with 2

local loss = ((a * b) + 1):sum()
loss:backward()

print(a.grad:get({ 1, 1 }))    -- 2   (d loss / d a[1,1] = b[1,1])
Flow.Destroy("numbers")        -- free the name when you are done
```

That is the whole shape of the API. The rest of this guide is the details.

---

## 4. Create a flow definition

### 4.1 The minimum

```lua
local F = Flow.New("my-elements", {
    elementConstructor = function(n) return n end,
    elementToNumber    = function(x) return x end,
})
```

`Flow.New(name, config)` does three things:

- refuses a name that is already taken: `Flow exists: <name> (call Flow.Destroy first)`
- refuses a non-table config: `Flow.New needs a config table`
- **copies** your config table, so editing your table later does not change the flow

Both functions are optional at runtime. When you leave them out, Flow uses an identity
element (the number itself) and an identity projection. `elementToNumber` is only needed
when your element is not a number:

```lua
-- throws at the first numeric fallback:
-- "Flow: config.elementToNumber is required for non-numeric elements"
```

### 4.2 Every config key

| key | type | default | what it does |
| --- | --- | --- | --- |
| `elementConstructor` | `(number) -> T` | identity | builds an element from a number; used by `full`, `zeros`, `ones` fallbacks, `pow`, `clamp`, numeric fallbacks |
| `elementToNumber` | `(T) -> number` | identity | projects an element to a number; used by the numeric fallback, masks, printing and interop |
| `zero` | `T?` | `elementConstructor(0)` | the value `:zeros()` fills with |
| `one` | `T?` | `elementConstructor(1)` | the value `:ones()` fills with |
| `differentiable` | `boolean?` | `true` | when `false`, no FlowTensor of this flow ever gets `requires_grad` |
| `metamethodAttempt` | `boolean?` | `false` | allows `+ - * /` and unary `-` on your elements to be tried before the numeric fallback |
| `operations` | table | `nil` | your element-level ops, keyed by op name: `add`, `sub`, `mul`, `div`, `pow`, `neg`, `conj`, `normalize`, `dot`, `cross`, or any name you invent |
| `autograd` | table | `nil` | your gradient rules, keyed by op name: `(grad, a, b) -> ga, gb` |

`zero` and `one` matter more than they look: for max-plus algebra the "zero" of addition
is `-math.huge`, and the numeric default of `0` would be silently wrong. Set them.

### 4.3 The registry

```lua
Flow.New("vec3", cfg)          -- registers
Flow.Exists("vec3")            -- true
Flow.Get("vec3")               -- the instance
Flow.List()                    -- { "vec3" } sorted
Flow.Destroy("vec3")           -- frees the name
Flow.Destroy("never-created")  -- no error
```

The registry is process-wide. Two scripts that both call `Flow.New("numbers", ...)`
collide unless one calls `Flow.Destroy` first. A name is never freed for you, so treat
a flow definition like a module, not like a value.

---

## 5. Constructors

All of these live on an instance and return a FlowTensor.

### 5.1 `F:new(data, shape?, requires_grad?)`

`new` is the flexible one. It accepts five kinds of input.

**a) A number — fill a shape.**

```lua
local t = F:new(0, { 3, 4 })        -- 12 elements, all elementConstructor(0)
local s = F:new(5)                  -- shape { 1 }
```

**b) A nested table — the shape is inferred.**

```lua
local m = F:new({ { 1, 2, 3 }, { 4, 5, 6 } })    -- shape { 2, 3 }
```

A ragged table is refused with a message that names the row:

```lua
F:new({ { 1, 2 }, { 3 } })
-- Flow:new: ragged nested table (first row has 2 items, row 2 does not)
```

**c) A flat table plus an explicit shape.**

```lua
local m = F:new({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
```

If the count does not match, Flow flattens and tries again, then refuses:

```lua
F:new({ 1, 2, 3 }, { 2, 2 })
-- Flow:new: data has 3 values, shape 2x2 needs 4
```

**d) A LewaTorch tensor — the numbers are copied through `elementConstructor`.**

```lua
local raw = LewaTorch.randn({ 2, 3 })
local t = F:new(raw)
local t2 = F:new(raw, { 2, 3 })     -- shape must agree, or it raises
```

A passing shape must match exactly. Rank and each dimension are checked:

```
Flow:new shape rank mismatch
Flow:new shape mismatch
```

**e) Another FlowTensor of the same flow — a clone.**

```lua
local copy = F:new(t)
```

A FlowTensor from a different flow is refused:

```
Flow:new: FlowTensor belongs to a different flow
```

**f) Any other non-table value — fill every element with it.**

This is how you build a tensor of structs without a constructor function:

```lua
local v = Vector3.new(1, 2, 3)
local t = F:new(v, { 2, 2 })     -- four copies of v
```

Note the order of the checks: a number fill uses `elementConstructor`; a non-number,
non-table fill copies the value as it is.

### 5.2 `F:zeros(shape, requires_grad?)` and `F:ones(shape, requires_grad?)`

```lua
local z = F:zeros({ 2, 2 })          -- config.zero, or elementConstructor(0)
local o = F:ones({ 3 }, true)         -- config.one, or elementConstructor(1), needs grad
```

`zeros` and `ones` copy `config.zero` / `config.one` per element, so a table element is
not shared between cells. This matters: mutating one cell of a zeros tensor cannot
change another.

### 5.3 `F:full(shape, value, requires_grad?)`

```lua
local t = F:full({ 2, 2 }, 7)
local u = F:full({ 2 }, Vector3.new(0, 1, 0))
```

A number value goes through `elementConstructor`. A table value is deep-copied per
element. Anything else is stored as it is.

### 5.4 `F:wrap(elements, shape)`

`wrap` takes elements you already built. The count must equal the numel.

```lua
local t = F:wrap({ { 1, 2 }, { 3, 4 } }, { 2, 2 })
F:wrap({ 1, 2, 3 }, { 2, 2 })
-- FlowTensor.wrap: element count must match shape numel
```

When the flow is **not** numeric, plain numbers in the list are converted through
`elementConstructor`. That makes `wrap` convenient for mixed lists.

### 5.5 `F:tensor(t)`

Wraps a LewaTorch tensor as a FlowTensor. The result never carries a gradient — the
numeric tensor is a projection, not part of the FlowTensor graph.

```lua
local t = F:tensor(LewaTorch.zeros({ 2, 2 }))
F:tensor({ 1, 2, 3 })
-- Flow:tensor needs a LewaTorch.Tensor
```

### 5.6 `requires_grad`

The third argument of `new`, `zeros`, `ones` and `full` asks for a gradient. Three
things can still turn it off:

- `config.differentiable == false` — the flow is never differentiable
- `:requires_grad_(false)` afterwards
- in-place ops refuse a tensor that has a gradient (see section 11)

```lua
local w = F:new({ { 0.1, 0.2 } }, nil, true)
w.requires_grad          -- true
w:requires_grad_(false)  -- returns self, now false
```

---

## 6. Reading and writing elements

### 6.1 The element array is the truth

```lua
local t = F:new({ { 1, 2 }, { 3, 4 } })
t.elements          -- { 1, 2, 3, 4 }   flat, row-major
t.numel             -- 4
t.shape             -- { 2, 2 }
t.ndim              -- 2
```

Mutating `t.elements[i]` directly is allowed but bypasses every check. Prefer the
methods below.

### 6.2 `get`, `at`, `item`

```lua
t:get({ 2, 1 })     -- 3      one index per dimension
t:at(3)             -- 3      flat, 1-based
t:item()            -- the one element of a single-element tensor
```

`get` checks the rank:

```lua
t:get({ 1 })
-- FlowTensor.get needs one index per dimension
```

### 6.3 `set_`, `fill_`, `zero_`

```lua
t:set_({ 1, 1 }, 99)
t:fill_(0)
t:zero_()
```

All three return the tensor, so they chain. All three are in-place, so the rules of
section 11 apply — a tensor with `requires_grad` refuses them.

### 6.4 `to_table` and `to_tensor` — go numeric

```lua
local nums = t:to_table()       -- { number } through elementToNumber, flat
local raw  = t:to_tensor()      -- a real LewaTorch.Tensor
local raw2 = t.tensor           -- same thing, built lazily and cached
```

`.tensor` is the interesting one. Flow builds and caches the numeric tensor the first
time you read it, and throws the cache away when an in-place op changes the elements.
A forward pass that never reads `.tensor` never pays for it.

### 6.5 Copies

```lua
local c = t:clone()        -- new leaf, same elements, requires_grad false
local d = t:detach()       -- new leaf, no gradient, same elements
t:copy_(other)             -- overwrite elements from a FlowTensor or a Tensor
```

`clone` and `detach` both produce leaves. `clone` keeps `requires_grad` false in v2 —
ask again with `:requires_grad_(true)` if you need it.

`copy_` accepts a FlowTensor of the same flow or a LewaTorch tensor, and checks the count:

```
FlowTensor.copy_: numel mismatch
FlowTensor.copy_ needs a tensor source, got <type>
```

### 6.6 Gradient handles

```lua
t.grad                 -- FlowTensor or nil
t:zero_grad()          -- t.grad = nil
t:retain_grad()        -- returns self (v2 keeps every gradient already)
```

`.grad` is a **FlowTensor**, so it is element-typed:

```lua
t.grad:get({ 1, 1 })            -- the element
t.grad.tensor                   -- the numbers, if you want them
```

---

## 7. Arithmetic, with broadcasting

```lua
local a = F:new({ { 1, 2 }, { 3, 4 } })
local b = F:new({ 10, 20 })              -- shape { 2 }

local s = a + b        -- same as a:add(b)
local m = a * b
local q = a / 2
local n = -a
```

Operators are the same functions: `+ - * /` and unary `-` map to `add`, `sub`, `mul`,
`div`, `neg`. Everything else has a named method.

Broadcasting is right-aligned and size-1 dimensions expand:

```lua
local x = F:new({ 2, 3 })       -- shape { 2 }
local y = F:new({ 1, 1 })       -- shape { 2, 2 }
y:add(x)                        -- shape { 2, 2 }, x is added along the last dim
```

Shapes that do not line up are refused:

```
FlowTensor: operand shapes are not broadcastable
```

The backward pass of a broadcast sums the gradient back down to each operand's own
shape, so a broadcast weight still gets the right gradient.

### 7.1 The unary table

`neg abs sqrt exp log tanh sin cos sigmoid relu sign floor ceil round square reciprocal`

```lua
local t = F:new({ -1, 0.5 })
t:abs()
t:relu()
t:sigmoid()
```

### 7.2 `pow` and `clamp`

```lua
t:pow(3)          -- exponent is a plain number, not an element
t:clamp(0, 1)     -- bounds are plain numbers
```

### 7.3 Dtypes and mixed arithmetic

A FlowTensor's element array has no dtype: `.dtype` reads `Float32` (see Limits). The LewaTorch tensor
arithmetic used by numeric projections has one mixed-dtype rule:

- **Elementwise promotes.** `add`, `sub`, `mul`, `div` and `pow` promote two float inputs to the wider
  dtype. `float32 + float64` returns `Float64`.
- **Gradients stay narrow.** Backward returns each input's gradient in that input's own dtype. An `f32`
  leaf gets an `f32` grad even when the op promoted its result to `f64`, in both operand orders.
- **The matmul family refuses.** `matmul`, `outer`, `mv` and `bmm` reject mixed-dtype operands instead of
  downcasting one side:

```
matmul: mixed dtypes LewaTorch.DType.Float32 and LewaTorch.DType.Float64 are not supported; cast one tensor first
```

Cast one operand first with `:to('float64')` or `:to('float32')`. `addmm` refuses mixed dtypes the same way.

---

## 8. Selecting elements

The mask rule is the same everywhere: a mask element is **true when its number is not
zero**.

```lua
local t = F:new({ 1, 2, 3, 4 })
local mask = F:new({ 1, 0, 1, 0 })

t:where(mask, 0)          -- { 1, 0, 3, 0 }   keep t where the mask is set
t:masked_fill(mask, 9)    -- { 9, 2, 9, 4 }   write 9 where the mask is set
```

A mask may be a FlowTensor of the same flow or a LewaTorch tensor. The sizes must match:

```
FlowTensor.where: mask numel mismatch
FlowTensor: mask must be a FlowTensor or a Tensor
FlowTensor: mask flow mismatch
```

`other` in `where` can be a number, a FlowTensor or a LewaTorch tensor.

`masked_select` and `index_select` come from the delegate list in section 9 and work
on the numeric projection.

---

## 9. Every Tensor method is available

FlowTensor has a fallback index. When you call a method that is not a FlowTensor
native, Flow does this:

1. projects the FlowTensors to numeric LewaTorch tensors,
2. runs the real Tensor method,
3. wraps the result back as a FlowTensor,
4. builds a **numeric replay** forward so `backward` can use finite differences.

```lua
local t = F:new({ { 1, 2 }, { 3, 4 } }, nil, true)
local r = t:reshape({ 4 })
local u = t:transpose(1, 2)
local s = t:sum()
local g = t:matmul(t)
```

That is why `matmul`, `sum`, `mean`, `max`, `min`, `dot`, `norm`, `reshape`,
`flatten`, `transpose`, `t`, `permute`, `squeeze`, `unsqueeze`, `narrow`, `argmax`,
`argmin`, `logsumexp`, `softmax`, `var`, `std`, `cumsum`, `all`, `any`, `where`,
`masked_fill`, `index_select` and `masked_select` all appear in the native list but
only some have analytic gradients: the rest use finite differences.

Some methods are deliberately denied, because they would break the element array or the
graph:

```
destroy  backward_async  set_config  get_config  compile  in_place
scatter_  map_  log_  log2_  log10_  log1p_
```

Calling one raises:

```
FlowTensor.<name> is not supported; operate on .tensor explicitly
```

---

## 10. Custom operations

### 10.1 Named ops with `:op`

```lua
local F = Flow.New("dual", {
    elementConstructor = function(n) return { v = n, d = 0 } end,
    elementToNumber    = function(x) return x.v end,
    operations = {
        add = function(a, b) return { v = a.v + b.v, d = a.d + b.d } end,
        mul = function(a, b) return { v = a.v * b.v, d = a.v * b.d + a.d * b.v } end,
        exp = function(a)
            local e = math.exp(a.v)
            return { v = e, d = e * a.d }
        end,
    },
})

local x = F:new(2, { 1 }, true)   -- v = 2, d = 0
x.elements[1].d = 1                -- seed the derivative
local y = x:exp()
print(y.elements[1].v, y.elements[1].d)   -- 7.389..., 7.389...
```

`:op(name, ...)` requires the name to exist in `config.operations`:

```
Flow: operation 'foo' is not defined
```

`:op` accepts zero arguments (unary), a number, a FlowTensor, or a plain value.

### 10.2 The resolution order

Every built-in element op is resolved in this order:

1. `config.operations[name]`, when it is a function.
2. A native metamethod, **only** when `config.metamethodAttempt = true` and the sample
   elements support the operator.
3. The numeric fallback: project both operands with `elementToNumber`, apply the plain
   arithmetic, wrap the answer with `elementConstructor`.

That order is why a custom `mul` always wins, and why `metamethodAttempt` is off by
default: it costs a `pcall` per op.

### 10.3 `metamethodAttempt`

```lua
local F = Flow.New("vec", {
    elementConstructor = function(n) return Vector3.new(n, n, n) end,
    elementToNumber    = function(v) return v.X end,
    metamethodAttempt  = true,
})
```

With `metamethodAttempt = true`, `+ - * /` and unary `-` are tried on your elements
before the numeric fallback. `Vector3` supports all of them, so `add`, `sub`, `mul`,
`div` and `neg` stop being size-1 component-wise and become real vector arithmetic.
Anything else (`exp`, `tanh`, `sqrt`, ...) still falls back to numbers, which is why a
flow like this usually defines its own `operations` table as well.

---

## 11. In-place operations

```lua
local buf = F:wrap({ 1, 2, 3, 4 }, { 2, 2 })   -- a leaf with no gradient
buf:add_(1)      -- { 2, 3, 4, 5 }
buf:mul_(2)      -- { 4, 6, 8, 10 }
buf:fill_(0)     -- every element 0
buf:zero_()      -- every element config.zero
```

Two hard rules, both checked before anything is written:

```
add_: in-place is not allowed on a requires_grad tensor
add_: in-place is only allowed on a leaf tensor
```

So an in-place op is for buffers only: optimizer steps on element arrays, scratch
space, accumulated statistics. It is not a shortcut around autograd.

The operand rules:

```
FlowTensor: flow mismatch
FlowTensor: in-place operand numel mismatch
FlowTensor: unsupported in-place operand <type>
```

In-place ops drop the cached numeric tensor, so the next `.tensor` read rebuilds it.

---

## 12. Autograd

### 12.1 The basics

```lua
local F = Flow.New("numbers", {})
local w = F:new({ { 1, 2 }, { 3, 4 } }, nil, true)
local x = F:new({ { 1, 0 }, { 0, 1 } })

local y = w:matmul(x)
local loss = y:sum()          -- shape { 1 }: every element reduced to one
loss:backward()

print(w.grad:get({ 1, 1 }))    -- 1
print(x.grad)                   -- nil: x was built without requires_grad
print(loss:at(1))               -- the single loss value
```

`backward` takes an optional incoming gradient. It **replaces** each `.grad`; it does not add
to a previous value. Measured on a clone: a second backward through a new graph gave `3`
where the old gradient was `2`, not `5`. So `zero_grad()` is not needed for correctness —
it frees memory and makes a stale value impossible to read by accident.

```lua
w:zero_grad()       -- w.grad = nil
```

### 12.2 Which ops have analytic gradients

| kind | ops | gradient |
| --- | --- | --- |
| elementwise binary | `add sub mul div` | analytic, element-typed |
| elementwise unary | `neg pow` | analytic, element-typed |
| matrix | `matmul` | analytic, 2-D only |
| reduction | `sum mean` | analytic, reduce-all |
| shape | `reshape flatten transpose t permute squeeze unsqueeze narrow` | analytic, identity through the shape map |
| scan | `cumsum` | analytic, reverse accumulation |
| selection | `where masked_fill masked_select index_select` | analytic, through the mask/map |
| custom | `:op(name, ...)` with an `autograd[name]` rule | your rule |
| everything else | delegated Tensor methods | central finite differences |

Analytic rules are written with **your own element ops**, so they stay correct when the
elements are not numbers.

### 12.3 Custom gradient rules

```lua
local F = Flow.New("dual", {
    elementConstructor = function(n) return { v = n, d = 0 } end,
    elementToNumber    = function(x) return x.v end,
    operations = {
        mul = function(a, b) return { v = a.v * b.v, d = a.v * b.d + a.d * b.v } end,
    },
    autograd = {
        mul = function(g, a, b)
            return { v = g.v * b.v, d = 0 }, { v = g.v * a.v, d = 0 }
        end,
    },
})
```

The signature is `(grad, a, b) -> ga, gb`, where `grad` is one element of the output
gradient. A unary op receives `(grad, a)` and returns one value.

`backwardAdd` is the legacy name for the `add` rule; both are accepted.

### 12.4 What falls back to finite differences

Anything without a rule and without a built-in. That is correct but slow: it replays
the forward numeric projection twice per element. Two ways to control it:

```lua
-- force the old finite-difference path for every "general" node, to compare:
_G.__lewaTorchFlowForceFD = true

-- ask for no autograd at all:
differentiable = false
```

`differentiable = false` also blocks `requires_grad_`, so a whole flow can be declared
inference-only.

### 12.5 Reading gradients

`.grad` is element-typed. For a numeric flow it is just numbers:

```lua
local gw = w.grad:get({ 1, 1 })
```

For a struct flow it is a struct:

```lua
local g = w.grad:get({ 1, 1 })
print(g.v, g.d)
```

If you want the numeric view of a gradient, use `w.grad.tensor`.

---

## 13. Recipes

### 13.1 Complex numbers

```lua
local Complex = {}
local function cx(re, im) return { re = re, im = im } end

local F = Flow.New("complex", {
    elementConstructor = function(n) return cx(n, 0) end,
    elementToNumber    = function(z) return math.sqrt(z.re * z.re + z.im * z.im) end,
    zero               = cx(0, 0),
    one                = cx(1, 0),
    operations = {
        add  = function(a, b) return cx(a.re + b.re, a.im + b.im) end,
        sub  = function(a, b) return cx(a.re - b.re, a.im - b.im) end,
        mul  = function(a, b) return cx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re) end,
        div  = function(a, b)
            local d = b.re * b.re + b.im * b.im
            return cx((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d)
        end,
        neg  = function(a) return cx(-a.re, -a.im) end,
        conj = function(a) return cx(a.re, -a.im) end,
        pow  = function(a, e) return cx(math.cos(e), math.sin(e)) end,
    },
})

local z = F:wrap({ cx(1, 2), cx(3, -1) }, { 2 })
local w = F:wrap({ cx(0, 1), cx(2, 0) }, { 2 })
local p = z:mul(w)
print(p:get({ 1 }).re, p:get({ 1 }).im)          -- -2, 1
print(z:op("conj"):get({ 1 }).im)                -- -2
```

### 13.2 Dual numbers for hand-rolled derivatives

```lua
local F = Flow.New("dual", {
    elementConstructor = function(n) return { v = n, d = 0 } end,
    elementToNumber    = function(x) return x.v end,
    operations = {
        add = function(a, b) return { v = a.v + b.v, d = a.d + b.d } end,
        mul = function(a, b) return { v = a.v * b.v, d = a.v * b.d + a.d * b.v } end,
        exp = function(a) local e = math.exp(a.v) return { v = e, d = e * a.d } end,
        tanh = function(a) local t = math.tanh(a.v) return { v = t, d = (1 - t * t) * a.d } end,
    },
})

local x = F:new(1.2, { 1 })
x.elements[1].d = 1
local y = x:exp():tanh()
print(y.elements[1].d)      -- d/dx of tanh(exp(x)) at 1.2
```

### 13.3 Max-plus (tropical) algebra

Here the plus of the ring is `max`, and the "zero" element is `-math.huge`.

```lua
local F = Flow.New("maxplus", {
    elementConstructor = function(n) return n end,
    elementToNumber    = function(x) return x end,
    zero               = -math.huge,
    one                = 0,
    operations = {
        add = function(a, b) return math.max(a, b) end,     -- ring addition
        mul = function(a, b) return a + b end,              -- ring multiplication
        pow = function(a, e) return a * e end,
    },
})

local a = F:new({ { 1, 3 }, { 2, 0 } })
local b = F:new({ { 2, 1 }, { -1, 5 } })
local c = a:mul(b)
print(c:get({ 1, 1 }), c:get({ 1, 2 }))    -- 3, 4
```

### 13.4 Quantized values

```lua
local SCALE = 127
local F = Flow.New("q8", {
    elementConstructor = function(n) return math.floor(n * SCALE + 0.5) end,
    elementToNumber    = function(q) return q / SCALE end,
    operations = {
        add = function(a, b) return a + b end,
        sub = function(a, b) return a - b end,
    },
    differentiable = false,     -- rounding is not differentiable
})
```

### 13.5 A tiny training loop with element weights

```lua
local F = Flow.New("numbers", {})
local w = F:new({ { 0.1, -0.2 }, { 0.3, 0.4 } }, nil, true)
local b = F:zeros({ 2 }, true)

for step = 1, 50 do
    w:zero_grad()
    b:zero_grad()

    local x = F:new({ { 1, 0 }, { 0, 1 } })
    local y = F:new({ { 1, 0 }, { 0, 1 } })

    local pred = w:matmul(x):add(b)
    local diff = pred:sub(y)
    local loss = diff:mul(diff):sum()

    loss:backward()

    -- plain SGD on the element arrays: this is what in-place ops are for
    for i = 1, w.numel do w.elements[i] -= 0.1 * w.grad.elements[i] end
    for i = 1, b.numel do b.elements[i] -= 0.1 * b.grad.elements[i] end
end
```

### 13.6 Mixing Flow with the rest of LewaTorch

```lua
local t = F:new({ { 1, 2 }, { 3, 4 } })
local raw = t.tensor                       -- numeric LewaTorch.Tensor
local printed = tostring(raw)              -- Flow has no printer of its own
local back = F:tensor(raw)                 -- numeric -> Flow, no gradient
```

A plain LewaTorch tensor is accepted as a **constant** operand by arithmetic and by the
delegate methods, so you can mix a numeric mask or a numeric bias into a Flow graph
without converting it first.

---

## 14. Limits

These are the v2 limits. They are real, so plan around them.

- **`matmul` is 2-D.** Higher ranks are not supported by the analytic rule.
- **`sum` and `mean` reduce everything**, and the result has shape `{ 1 }`.
- **`argmax` and `argmin` need a dimension**: `argmax()` without one raises
  `FlowTensor.argmax needs a dim`.
- **`backward` replaces `.grad`;** it does not accumulate.
- **`.dtype` on a FlowTensor reads `Float32`.** The element array has no dtype; the
  numeric projection does.
- **Finite-difference backward is the default for delegated ops.** It is exact enough
  for a test, too slow for training.
- **The registry is global and names are never freed for you.**
- **In-place ops need a leaf with no gradient.**
- **`retain_grad` does nothing.** Gradients are always kept.
- **`elements` is public.** Writing to it directly skips every check, including the
  numeric cache invalidation. Use `set_` and friends.

---

## 15. Error messages, in one place

| message | cause |
| --- | --- |
| `Flow.New needs a config table` | `Flow.New(name, nil)` |
| `Flow.New needs a name` | empty or non-string name |
| `Flow exists: <name> (call Flow.Destroy first)` | the name is taken |
| `Flow has no operation '<op>'; define config.operations.<op>` | numeric fallback for an op that has no plain form |
| `Flow: config.elementToNumber is required for non-numeric elements` | fallback reached on a struct flow |
| `Flow: operation '<op>' is not defined` | `:op` with a name missing from `config.operations` |
| `Flow:new needs a non-empty array` | `F:new({})` |
| `Flow:new: ragged nested table ...` | uneven rows |
| `matmul: mixed dtypes <A> and <B> are not supported; cast one tensor first` | mixed dtypes in matmul/outer/mv/bmm |
| `Flow:new: data has N values, shape ... needs M` | count mismatch |
| `Flow:new shape rank mismatch` / `Flow:new shape mismatch` | shape given for a tensor input |
| `Flow:new: FlowTensor belongs to a different flow` | reuse across flows |
| `Flow:tensor needs a LewaTorch.Tensor` | `F:tensor` on a table |
| `FlowTensor.wrap: element count must match shape numel` | bad `wrap` |
| `FlowTensor.get needs one index per dimension` | short index list |
| `FlowTensor: element count must match shape numel` | internal `fromElements` guard |
| `FlowTensor.copy_: numel mismatch` | bad `copy_` |
| `FlowTensor: operand shapes are not broadcastable` | bad broadcast |
| `FlowTensor: mask numel mismatch` / `FlowTensor: mask must be a FlowTensor or a Tensor` | bad mask |
| `FlowTensor: flow mismatch` | operands from two flows |
| `add_: in-place is not allowed on a requires_grad tensor` | in-place on a grad tensor |
| `add_: in-place is only allowed on a leaf tensor` | in-place on an op result |
| `FlowTensor.<name> is not supported; operate on .tensor explicitly` | denied delegate |
| `FlowTensor has no method <name>` | delegate for a name the Tensor does not have |

---

## 16. Appendix: the native method list

`matmul sum mean max min dot norm reshape flatten transpose t permute squeeze
unsqueeze narrow max(dim) min(dim) argmax argmin logsumexp softmax var std cumsum all
any where masked_fill index_select masked_select abs sqrt exp log tanh sin cos sigmoid
relu sign floor ceil round square reciprocal clamp pow neg get at item set_ fill_ zero_
to_table to_tensor clone copy_ detach add sub mul div add_ sub_ mul_ div_ zero_grad
requires_grad_ retain_grad op(name, ...)`

Everything else still reaches the numeric Tensor through the delegate, with finite
differences for the backward pass.

---

## 17. A checklist for a new element type

1. Write `elementConstructor` and `elementToNumber`. If the type is not numeric,
   `elementToNumber` is mandatory.
2. Set `zero` and `one` if `0` and `1` are not the identities of your ring.
3. Define `operations` for every op you intend to call. Start with `add`, `sub`, `mul`,
   `div`, then add the unary ops you actually use.
4. Decide `differentiable`. Set it to `false` for anything with rounding, a lookup or a
   comparison in it.
5. Add `autograd` rules for the ops you train. Anything without a rule still trains,
   but by finite differences.
6. Set `metamethodAttempt = true` only when your elements are native Roblox types whose
   operators mean what you want.
7. Test with `F:wrap` on hand-built elements before you trust `F:new`.
8. Call `Flow.Destroy(name)` when the definition is no longer needed.
