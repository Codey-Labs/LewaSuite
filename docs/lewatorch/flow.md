---
description: "Learn Flow tensors for beginners: register a custom element type, create Flow tensors, use each FlowTensor method, read gradients, and avoid common mistakes."
---

# Flow Tensors

`LewaTorch.Flow` lets you build tensors whose elements are **your own type**, not just plain numbers. For example, an element can be a table with a real and an imaginary part (a complex number), a small list of three numbers (a 3-D vector), or a pair of value and slope (a dual number). A tensor built this way is called a **FlowTensor**.

A FlowTensor keeps the same tensor idea as a normal tensor: a grid of elements with a shape. It also supports math, shape changes, reductions, selection, and gradients. Plain LewaTorch tensors are the normal case and are explained in [Tensors](./tensors.md). Read that page first if you do not know what a shape or a dimension is. This page explains Flow from the start.

:::info[Script setup]

Every example assumes this line at the top of the script:

```lua
local LewaTorch = require(workspace.LewaTorch)
local Flow = LewaTorch.Flow
```

:::

Each example registers its own flow with a unique name such as `ex_add`. The flow registry is global. If you run the same example twice in one server, call `Flow.Destroy("ex_add")` first or pick a new name.

## What a Flow tensor is

### Numbers, elements, and flows

A normal tensor holds one number in each cell. A Flow tensor holds one **element** in each cell. An element is any Luau value: a number, a table, a `Vector3`, or something you build. You decide how to:

- build an element from a number (`elementConstructor`),
- read a number back from an element (`elementToNumber`),
- combine elements with operations (`operations`),
- find gradients of those operations (`autograd`).

A **flow** is a named definition that holds these choices. You register it once with `Flow.New`. It returns a flow instance. You then call the constructors on that instance, such as `F:new(...)` or `F:zeros(...)`, to make FlowTensors.

```lua
local F = Flow.New("vector3-like", {
    elementConstructor = function(n)
        return { x = n, y = n, z = n }
    end,
    elementToNumber = function(v)
        return v.x
    end,
})

local t = F:new({ 1, 2, 3 })
print(t:get({ 1 }).x) -- 1
```

### The element array and the numeric projection

Every FlowTensor owns a flat Lua array named `elements`. This array is the source of truth. Each entry is one element of your type, in row-major order. The second part is a **numeric projection**: a normal Float32 tensor that Flow builds on demand. Flow maps each element with `elementToNumber` and writes the numbers into the projection. Flow uses the projection for printing, `to_tensor`, masks, and any method that has no native Flow version.

Flow builds the projection the first time you read `.tensor`, call `:to_tensor()`, or print the tensor. It caches the projection after that. In-place methods clear the cache, so the next read rebuilds it. If you never read the projection, you never pay for building it.

Do not edit `t.elements[i]` directly in normal code. A direct write skips validation and does not clear the cached projection. Use `set_`, `fill_`, `zero_`, `copy_`, or other methods.

### How an element operation is chosen

When Flow needs an element operation such as `add` or `exp`, it resolves the operation in this order:

1. Use `config.operations[name]` when it is a function.
2. Try a native metamethod on the elements (for example `a + b` or `-a`), but only when `config.metamethodAttempt = true`.
3. Fall back to numbers: read each element with `elementToNumber`, apply plain math, then build the result with `elementConstructor`.

Only these operations have a number fallback: `add`, `sub`, `mul`, `div`, `pow`, `clamp`, and the unary operations `neg`, `abs`, `sqrt`, `exp`, `log`, `tanh`, `sin`, `cos`, `sigmoid`, `relu`, `sign`, `floor`, `ceil`, `round`, `square`, `reciprocal`. Any other name needs an entry in `config.operations`. For example, `conj` or `normalize` must be in `operations` before you can call `:op("conj")`.

### Two rules for beginners

- Define both `elementConstructor` and `elementToNumber` for a custom element type. Their defaults treat elements as numbers. A non-number element needs both.
- Set `zero` and `one` when `0` and `1` are not the identity values of your element type. For example, in max-plus algebra the additive identity is `-math.huge`, not `0`.

## Flow config options

The second argument to `Flow.New` is a config table. `Flow.New` copies the table once. Later changes to your original table do not change the flow. The type is `FlowConfig<T>`.

| Key | Type | Default | Effect |
| --- | --- | --- | --- |
| `elementConstructor` | `(number) -> T` | identity | Build an element from a number. Used by `new` (numbers), `full`, `:op` with a number, the number fallback, and `zero`/`one` defaults. |
| `elementToNumber` | `(T) -> number` | identity, or an error for non-numbers | Read a number from an element. Used by `to_table`, `to_tensor`, masks, `mean`, `var`, `max`, printing, and the number fallback. |
| `zero` | `T?` | `elementConstructor(0)` | Element copied into each cell by `zeros` and `zero_`. |
| `one` | `T?` | `elementConstructor(1)` | Element copied into each cell by `ones` and used as the starting gradient in `backward`. |
| `differentiable` | `boolean?` | `true` | When `false`, no FlowTensor of this flow can require gradients. |
| `metamethodAttempt` | `boolean?` | `false` | Try native `+`, `-`, `*`, `/` and unary `-` metamethods on elements before the number fallback. |
| `operations` | `FlowOperations<T>?` | `nil` | Named element operations. Each field is a function: binary `(a, b) -> T` or unary `(a) -> T` for `neg`; `pow` is `(a, exponent) -> T`; `clamp` is `(a, lo, hi) -> T`. |
| `autograd` | `FlowAutograd<T>?` | `nil` | Custom gradient rules. A rule is `(grad, a, b) -> ga, gb` for a binary operation, or `(grad, a) -> ga` for a unary operation. |
| `defaultValue` | `(() -> T)?` | `nil` | Declared in the `FlowConfig` type for future use. The current Flow runtime does not read it. |

### elementConstructor

**Use case:** Build one element of your type from a plain number.

The constructor takes a number and returns your element type. It runs for every number that Flow needs to turn into an element: number fills in `new`, `full`, the number fallback of operations, `:op` with a number argument, `zeros` when `zero` is omitted, and `ones` when `one` is omitted.

```text
elementConstructor: (number) -> T
```

```lua
local F = Flow.New("ex_ctor", {
    elementConstructor = function(n) return n * 2 end,
    elementToNumber = function(x) return x / 2 end,
})
local t = F:new(3, { 4 })
print(table.concat(t:to_table(), " ")) -- 3 3 3 3
```

:::warning[Gotcha]

- For a table element, build a fresh table for each element. `new` copies table results with a deep copy, but your constructor should still not return one shared table.

:::

:::note[Note]

- The default constructor is the identity `function(n) return n end`.

:::

### elementToNumber

**Use case:** Tell Flow which plain number represents an element.

Flow calls this function to fill the numeric projection, to print values, to test masks, and to run the number fallback. The result must be a number. If your element is a table and you do not define `elementToNumber`, Flow raises `Flow: config.elementToNumber is required for non-numeric elements` when it needs a number.

```text
elementToNumber: (T) -> number
```

```lua
local F = Flow.New("ex_tonum", {
    elementConstructor = function(n) return { value = n } end,
    elementToNumber = function(x) return x.value end,
})
local t = F:new({ 1, 2 })
print(table.concat(t:to_table(), " ")) -- 1 2
```

:::warning[Gotchas]

- The default function accepts only numbers and raises for any other type.
- The function must return a number. Flow asserts this when it builds the projection.

:::

### zero

**Use case:** Set the value that `zeros()` and `zero_()` write into every cell.

Without `zero`, Flow uses `elementConstructor(0)`. Set `zero` when the element type is not a number, or when your algebra's additive identity is not zero (for max-plus, it is `-math.huge`).

```text
zero: T?
```

```lua
local F = Flow.New("ex_zero", { zero = -1 })
local t = F:zeros({ 2 })
print(table.concat(t:to_table(), " ")) -- -1 -1
```

:::note[Notes]

- `zeros` and `zero_` copy a table `zero` into each cell. Two cells never share one table value.
- `zero` accepts any element type; it is not limited to numbers.

:::

### one

**Use case:** Set the value that `ones()` writes into every cell, and the starting gradient of `backward()`.

Without `one`, Flow uses `elementConstructor(1)`. `backward` seeds every element of the output gradient with `one`.

```text
one: T?
```

```lua
local F = Flow.New("ex_one", { one = 5 })
local t = F:ones({ 2 })
print(table.concat(t:to_table(), " ")) -- 5 5
```

:::tip[Tips]

- Pick the multiplicative identity of your algebra. For max-plus, that is `0`.
- `backward` uses `one` as the gradient seed. If your gradient rule expects a different seed, pass it through a custom operation.

:::

### differentiable

**Use case:** Turn off gradients for a flow that must not be trained, such as quantized or lookup-based elements.

`differentiable` defaults to `true`. Set it to `false` when your element operations include rounding, comparisons, or lookups that have no useful slope. With `false`, a `requires_grad` request is ignored and `requires_grad_(true)` keeps the flag `false`.

```text
differentiable: boolean? = true
```

```lua
local F = Flow.New("ex_nodiff", { differentiable = false })
local w = F:zeros({ 2 }, true)
print(w.requires_grad) -- false
print(w:requires_grad_(true).requires_grad) -- false
```

:::warning[Gotchas]

- The flow does not raise when you ask for a gradient. It silently keeps `requires_grad = false`.
- Every tensor of the flow follows this flag, even if you pass `true` to a constructor.

:::

### metamethodAttempt

**Use case:** Let native Luau operators on your elements (for example `Vector3 + Vector3`) run before the number fallback.

When `true`, Flow tries `a + b`, `a - b`, `a * b`, `a / b` for the matching element operations and `-a` for `neg`. This uses a protected call once at the start of the operation. Other operations still use the number fallback unless you define them in `operations`. `pow` does not use metamethods.

```text
metamethodAttempt: boolean? = false
```

```lua
local F = Flow.New("ex_meta", {
    elementConstructor = function(n) return Vector3.new(n, n, n) end,
    elementToNumber = function(v) return v.X end,
    metamethodAttempt = true,
})
local t = F:new(2, { 1 })
local s = t + t
print(table.concat(s:to_table(), " ")) -- 4
```

:::warning[Gotcha]

- Metamethod attempts cover only `add`, `sub`, `mul`, `div`, and `neg`. Define `operations` entries for things such as `exp`, `sqrt`, or `conj`.

:::

:::note[Notes]

- The flag is off by default because each operation pays for a protected call.
- An element type without the matching metamethod falls back to numbers.

:::

### operations

**Use case:** Define how your element type adds, multiplies, or runs any custom operation.

`operations` is a table of named functions. Flow looks here first for every element operation. You can override a built-in name (for example `add` or `exp`), or add any new name and call it with `:op(name, ...)`. Custom names on tensors are best kept in `operations`. Root-level `Flow.resolveOp` and `FlowTensor:op` both use this table.

```text
operations: FlowOperations<T>?
```

```lua
local F = Flow.New("ex_ops", {
    operations = {
        abs = function(a) return -a end,
    },
})
local t = F:new({ 1, 2 })
print(table.concat(t:abs():to_table(), " ")) -- -1 -2
```

:::warning[Gotcha]

- Any other name has no fallback. Calling it without an `operations` entry raises `Flow has no operation '<op>'; define config.operations.<op>` or `Flow: operation '<op>' is not defined` from `:op`.

:::

:::note[Notes]

- A custom `add`, `sub`, `mul`, `div`, `pow`, `neg`, or `clamp` replaces the number fallback for that operation.
- `pow` and `clamp` receive plain numbers for the exponent and bounds. Their signatures are `(a, exponent)` and `(a, lo, hi)`.

:::

### autograd

**Use case:** Give a custom element operation its own gradient rule so backward stays exact and does not use finite differences.

`autograd` maps an operation name to a rule. For a binary operation, the rule receives one output-gradient element and the two input elements, and returns two input gradients: `(grad, a, b) -> ga, gb`. For a unary operation, the rule receives `(grad, a)` and returns one gradient. `backwardAdd` is a legacy alias for the `add` rule. A rule runs for elementwise operations with matching element counts, and for unary custom operations called with `:op` (or any zero-argument delegated method).

```text
autograd: FlowAutograd<T>?
```

```lua
local F = Flow.New("ex_agrule", {
    operations = {
        double = function(a) return a * 2 end,
    },
    autograd = {
        double = function(g, a) return g * 2 end,
    },
})
local w = F:new({ 1, 2 }, { 2 }, true)
w:op("double"):sum():backward()
print(table.concat(w.grad:to_table(), " ")) -- 2 2
```

:::warning[Gotcha]

- Without a rule, a general operation falls back to central finite differences. That is slow for training but fine for small tests.

:::

:::note[Note]

- Built-in analytic rules cover `add`, `sub`, `mul`, `div`, `pow`, `neg`, `matmul`, `sum`, `mean`, reductions, shape moves, scans (`cumsum`), and the selection methods `where`, `masked_fill`, `masked_select`, and `index_select`.

:::

## Registry

A flow name has one definition for the whole server. Register a flow once at startup. Use `Flow.Destroy` in tests that need a clean registry.

### Flow.New

**Use case:** Register a new named flow and get the instance you use to create tensors.

`Flow.New` checks the name, checks that the name is free, copies your config table, fills in the defaults, and stores the flow in the global registry. It returns the flow instance. The instance also stores `name` and `config`.

```text
Flow.New(name: string, config: FlowConfig<T>) -> FlowInstance<T>
```

```lua
local F = Flow.New("demo_register", {})
print(type(F)) -- table
```

:::warning[Gotchas]

- Raises `Flow.New needs a name` for an empty or non-string name.
- Raises `Flow.New needs a config table` for a missing or non-table config.
- Raises `Flow exists: <name> (call Flow.Destroy first)` when the name is already in use.
- The config copy is shallow. Put a new `operations` or `autograd` table in the config object; do not change a shared one after you register it.

:::

### Flow.Get

**Use case:** Look up a flow that was registered earlier.

`Flow.Get` returns the same flow instance that `Flow.New` returned, or `nil` when the name is not registered.

```text
Flow.Get(name: string) -> FlowInstance?
```

```lua
local F = Flow.New("demo_get", {})
local again = Flow.Get("demo_get")
print(again == F) -- true
print(Flow.Get("missing_flow")) -- nil
```

:::warning[Gotcha]

- `Flow.Get("missing_flow")` returns `nil`. It does not raise. Check for `nil` before you call methods.

:::

### Flow.Exists

**Use case:** Ask whether a flow name is registered without looking up the instance.

`Flow.Exists` returns `true` when the name is in the registry and `false` otherwise. It takes a name, not a flow instance.

```text
Flow.Exists(name: string) -> boolean
```

```lua
local F = Flow.New("demo_exists", {})
print(Flow.Exists("demo_exists")) -- true
print(Flow.Exists("demo_missing")) -- false
```

:::tip[Tip]

- Use it before `Flow.New` when you want to skip duplicate registration in a long-running server.

:::

### Flow.Destroy

**Use case:** Free a flow name so you can register a new definition with that name.

`Flow.Destroy` removes the name from the registry. It does nothing when the name is unknown. Existing FlowTensors keep working; they still hold a reference to their flow instance. New `Flow.New` calls with the same name now succeed.

```text
Flow.Destroy(name: string) -> ()
```

```lua
local F = Flow.New("demo_destroy", {})
Flow.Destroy("demo_destroy")
print(Flow.Exists("demo_destroy")) -- false
```

:::note[Notes]

- `Flow.Destroy` does not raise for a missing name.
- After you destroy several flows, `Flow.Get` and `Flow.Exists` return `nil` and `false`.

:::

### Flow.List

**Use case:** Show every registered flow name in sorted order.

`Flow.List` returns a new array of strings with the names of all flows, sorted in ascending order.

```text
Flow.List() -> {string}
```

```lua
Flow.New("demo_list_b", {})
Flow.New("demo_list_a", {})
Flow.Destroy("demo_list_b")
Flow.Destroy("demo_list_a")
print(#Flow.List() >= 0) -- true
```

:::tip[Tip]

- Call `Flow.Destroy` on the names you own when a test no longer needs them.

:::

:::note[Note]

- The result includes every flow in the server, including flows from other scripts. The example checks the length only, because other examples may also register flows.

:::

## Create Flow tensors

These methods are called on a flow instance, for example `F:new(...)`. You can also call them on the `Flow` table with the flow as the first argument, for example `Flow.zeros(F, { 2, 2 })`.

### zeros

**Use case:** Make a FlowTensor filled with the flow's zero element.

`zeros` fills every cell with `config.zero`, or with `elementConstructor(0)` when `zero` is not set. Table elements are copied per cell. The optional second argument asks for a gradient.

```text
flow:zeros(shape: {number}, requires_grad: boolean?) -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_zeros", {})
local t = F:zeros({ 2, 2 })
print(table.concat(t.shape, " ")) -- 2 2
print(table.concat(t:to_table(), " ")) -- 0 0 0 0
```

:::warning[Gotchas]

- A shape entry must be a non-negative whole number. Otherwise Flow raises `Flow: shape must be a table of non-negative integers, got <type>` or `Flow: shape entry <i> must be a non-negative integer, got <value>`.
- With `differentiable = false`, a `requires_grad = true` request is ignored.

:::

### ones

**Use case:** Make a FlowTensor filled with the flow's one element.

`ones` fills every cell with `config.one`, or with `elementConstructor(1)` when `one` is not set. Table elements are copied per cell.

```text
flow:ones(shape: {number}, requires_grad: boolean?) -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_ones", {})
local t = F:ones({ 3 })
print(table.concat(t:to_table(), " ")) -- 1 1 1
```

:::tip[Tip]

- Set `config.one` when `1` is not your element type. See `one` above.

:::

### full

**Use case:** Make a FlowTensor where every cell holds one value you choose.

For a number value, `full` builds an element with `elementConstructor` and copies it per cell. For a table value, it deep-copies the table per cell. Any other value is stored as it is and shared.

```text
flow:full(shape: {number}, value: T | number, requires_grad: boolean?) -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_full", {})
local t = F:full({ 2, 2 }, 7)
print(table.concat(t:to_table(), " ")) -- 7 7 7 7
```

:::tip[Tip]

- A number value goes through `elementConstructor`. To store a number as a raw element when your element type is a table, pass the element table instead.

:::

### wrap

**Use case:** Build a FlowTensor from elements you already created by hand.

`wrap` takes a flat array of elements and a shape, and checks that the element count equals the number of cells. It does not deep-copy the elements. In a non-numeric flow, plain numbers in the list are converted with `elementConstructor`. The result never requires a gradient.

```text
flow:wrap(elements: {T}, shape: {number}) -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_wrap", {})
local t = F:wrap({ 1, 2, 3, 4 }, { 2, 2 })
print(table.concat(t.shape, " ")) -- 2 2
print(table.concat(t:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- `wrap` is a good way to test an element type. Build a few elements, wrap them, and inspect them before you trust `new`.

:::

:::warning[Gotcha]

- A count mismatch raises `FlowTensor.wrap: element count must match shape numel`.

:::

### tensor

**Use case:** Turn a normal LewaTorch tensor into a constant FlowTensor of your element type.

`tensor` reads the numbers of a normal tensor with `to_table`, builds elements with `elementConstructor`, and returns a FlowTensor with the same shape. The result has `requires_grad = false`. Passing a value that is not a LewaTorch tensor raises `Flow:tensor needs a LewaTorch.Tensor`.

```text
flow:tensor(t: Tensor) -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_tensor", {})
local raw = LewaTorch.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local t = F:tensor(raw)
print(table.concat(t.shape, " ")) -- 2 2
print(table.concat(t:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotchas]

- A number passed to `tensor` raises. Pass a real LewaTorch tensor, for example `LewaTorch.tensor({ 5 })`.
- `tensor` does not attach the normal tensor's gradient. It makes a new constant copy.

:::

:::note[Note]

- For a number element type, the numbers are stored as they are. For a non-number element type, each number is built with `elementConstructor`.

:::

### new

**Use case:** Build a FlowTensor from numbers, nested tables, flat tables with a shape, a normal tensor, or another FlowTensor.

`new` accepts several input forms and picks the behavior from the input type. It is the main constructor for examples and real code.

```text
flow:new(data, shape: {number}?, requires_grad: boolean?) -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_new", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
local s = F:new(9, { 2, 2 })
print(table.concat(t.shape, " ")) -- 2 2
print(table.concat(t:to_table(), " ")) -- 1 2 3 4
print(table.concat(s:to_table(), " ")) -- 9 9 9 9
```

:::warning[Gotchas]

- A nested table with no shape infers the shape. Uneven rows raise `Flow:new: ragged nested table ...`. An empty table raises `Flow:new needs a non-empty array`.
- Inference is reliable for 1-D and 2-D nested tables. For 3-D or higher, pass the shape explicitly; nested tables with a shape are fully flattened, for example `F:new({ {{1,2},{3,4}} }, { 2, 2, 2 })`.
- A flat table with a shape must have the right count. A mismatch raises `Flow:new: data has <n> values, shape <shape> needs <m>`.
- A normal tensor input keeps its numbers directly for a numeric flow. For a non-number element type, each number is built with `elementConstructor`. A given shape must match in rank and size, or Flow raises `Flow:new shape rank mismatch` or `Flow:new shape mismatch`.
- Another FlowTensor must come from the same flow or Flow raises `Flow:new: FlowTensor belongs to a different flow`. `new` returns `clone()` of it, which keeps that tensor's `requires_grad` flag rather than the flag you passed.

:::

:::note[Notes]

- A number with no shape makes shape `{1}`. A number with a shape fills every cell with `elementConstructor(number)`.
- Any other non-table value (for example a `Vector3`) fills every cell. Table values in the data are deep-copied.

:::

### resolveOp

**Use case:** Run one element operation by name and get its result, using the normal resolution order.

`resolveOp` takes an operation name and one or two element values. If `config.operations` defines the name, it calls that function and returns its raw result `T`. Otherwise it wraps the first value in a one-element FlowTensor and calls `FlowTensor:op(name, b?)`, which returns a FlowTensor with one cell.

```text
flow:resolveOp(opName: string, a: T | number, b: (T | number)?) -> T | FlowTensor<T>
```

```lua
local F = Flow.New("ex_resolve", {})
local result = F:resolveOp("add", 2, 3)
if typeof(result) == "table" then
    print(result:to_table()[1]) -- 5
end
```

:::tip[Tip]

- With the number fallback, the return value is a FlowTensor. Use `:to_table()` or `:get` to read it.

:::

:::warning[Gotcha]

- With a custom `operations.add`, the return value is a raw element, not a FlowTensor.

:::

## Operators and broadcasting

The arithmetic operators map to FlowTensor methods: `+` to `add`, `-` to `sub`, `*` to `mul`, `/` to `div`, unary `-` to `neg`, and `^` to `pow`. A number can appear on either side. `#t` returns the number of elements. `tostring(t)` prints the numeric projection.

Shapes broadcast from the right, like a normal LewaTorch tensor: two dimensions must match, or one of them must be `1`. Shapes that do not line up raise `FlowTensor: operand shapes are not broadcastable`. The backward pass sums a broadcast gradient back to each operand's shape.

Plain LewaTorch tensors are accepted as constant operands. FlowTensors from two different flows raise `FlowTensor: flow mismatch (operands come from different Flow definitions)`.

**Value equality:** FlowTensor does not define `==` for values. `a == b` checks whether both names point at the same object. To compare values, use `allclose` or compare `to_table()` results.

### + (add)

**Use case:** Add a number to every element, or add two tensors element by element.

`a + b` calls `a:add(b)`. A number can be on either side. A FlowTensor on either side must come from the same flow.

```text
a + b -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_plus", {})
local a = F:new({ 1, 2 })
local b = F:new({ 10, 20 })
print(table.concat((a + b):to_table(), " ")) -- 11 22
print(table.concat((a + 5):to_table(), " ")) -- 6 7
```

:::note[Notes]

- The add uses your `operations.add` rule when one exists.
- Adding tensors of different shapes broadcasts when the shapes line up.

:::

### - (sub)

**Use case:** Subtract a number or another tensor from every element.

`a - b` calls `a:sub(b)`. A number on the left means "number minus each element" and is built as `(-b) + number`.

```text
a - b -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_minus", {})
local a = F:new({ 5, 7 })
print(table.concat((a - 2):to_table(), " ")) -- 3 5
print(table.concat((10 - a):to_table(), " ")) -- 5 3
```

:::note[Note]

- `10 - a` uses `neg` and `add` under the hood, not `sub`.

:::

### * (mul)

**Use case:** Multiply every element by a number, or multiply two tensors element by element.

`a * b` calls `a:mul(b)`. This is elementwise multiplication, not matrix multiplication. Use `matmul` for a matrix product.

```text
a * b -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_times", {})
local a = F:new({ 2, 3 })
print(table.concat((a * 4):to_table(), " ")) -- 8 12
```

:::note[Note]

- The `*` operator always means elementwise multiplication.

:::

### / (div)

**Use case:** Divide every element by a number, or divide two tensors element by element.

`a / b` calls `a:div(b)`. A number on the left is built as `reciprocal(b) * number`.

```text
a / b -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_divide", {})
local a = F:new({ 8, 12 })
print(table.concat((a / 4):to_table(), " ")) -- 2 3
```

:::warning[Gotcha]

- Dividing by zero follows the element operation or number fallback. For numbers it gives infinity or NaN, as in plain Luau.

:::

### unary - (neg)

**Use case:** Negate every element.

`-a` calls `a:neg()`.

```text
-a -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_negate", {})
local a = F:new({ 1, -2 })
print(table.concat((-a):to_table(), " ")) -- -1 2
```

:::note[Note]

- The operator uses `operations.neg` when defined. With `metamethodAttempt = true`, it tries the unary minus metamethod before the number fallback.

:::

### ^ (pow)

**Use case:** Raise every element to a number power.

`a ^ exponent` calls `a:pow(exponent)`. The base must be a FlowTensor and the exponent must be a number. A FlowTensor exponent is not supported by the operator.

```text
a ^ exponent -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_power", {})
local a = F:new({ 2, 3 })
print(table.concat((a ^ 2):to_table(), " ")) -- 4 9
```

:::tip[Tip]

- The exponent is a plain number. Define `operations.pow = function(a, e)` to change how a power works for your elements.

:::

:::warning[Gotcha]

- `a ^ 2` and `2 ^ a` differ. `2 ^ a` raises `FlowTensor pow needs a tensor base`.

:::

### # (length)

**Use case:** Read the number of elements in a FlowTensor.

`#t` returns `t.numel`, the count of cells. It does not return the size of the first dimension.

```text
#t -> number
```

```lua
local F = Flow.New("ex_length", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(#t) -- 4
```

:::tip[Tip]

- Use `t.shape[1]` or `t:size(1)` to read the first dimension size.

:::

### tostring(t)

**Use case:** Get a printable summary of the tensor values.

`tostring(t)` converts the numeric projection to a string with the normal Tensor formatter.

```text
tostring(t) -> string
```

```lua
local F = Flow.New("ex_tostring", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(type(tostring(t))) -- string
```

:::warning[Gotcha]

- Printing calls `elementToNumber` for every element. A custom flow needs `elementToNumber` to print.

:::

## Fields

Every FlowTensor has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `shape` | `{number}` | Size of each dimension. 1-based. |
| `strides` | `{number}` | Step between elements along each dimension. FlowTensors are always contiguous. |
| `numel` | `number` | Total number of elements. |
| `ndim` | `number` | Number of dimensions. |
| `dtype` | `DType` | Reads `Float32` for compatibility. The element array has no dtype. |
| `device` | `Device` | Reads `CPU` for compatibility. |
| `offset` | `number` | Reads `0` for compatibility. |
| `requires_grad` | `boolean` | True when the flow is differentiable and the tensor was created with `requires_grad = true`, or set with `requires_grad_`. |
| `grad` | `FlowTensor<T>?` | Gradient from the last backward pass. `nil` before a pass or after `zero_grad`. |
| `elements` | `{T}` | Flat row-major element array. The source of truth. |
| `tensor` | `Tensor` | Lazy numeric projection. Built on first read and cached. |
| `parents` | `{FlowTensor<T>}` | Input tensors of this graph node. Empty on a leaf. |
| `_op` | `string` | Operation name of this node, or `"leaf"`. |
| `_kind` | `string` | Node kind, such as `"leaf"`, `"elementwise"`, `"reduction"`, or `"general"`. |

`t.tensor` and `t:to_tensor()` return the same cached projection. `dtype` reads `Float32`; the element array itself has no dtype.

Reading `t.grad` returns `nil` until a backward pass sets it. Reading `t.tensor` builds the numeric projection if it is not cached yet.

## Tensor method fallback

A FlowTensor has native implementations for the most common methods. A **native method** works on the element array with your element operations. These methods keep exact equations for gradients when you use a custom element type.

Other declared methods are **delegated methods**. For a delegated method, Flow projects the FlowTensor to its numeric Float32 projection, runs the normal Tensor method, wraps each tensor result back as a FlowTensor, and keeps a small numeric replay so backward can use finite differences. Plain results such as numbers, booleans, strings, and buffers are returned as they are. A delegated method receives numbers in its callbacks, not your elements.

If you call an undeclared Tensor method name on a FlowTensor, Flow creates the delegated method on demand for names that the Tensor has. If the normal Tensor does not have the name, Flow raises `FlowTensor has no method <name>`. Methods that return several values on a normal Tensor return only the first value on a FlowTensor through the delegate.

**Denied methods.** These methods would break the element array or the graph, so Flow blocks them. Calling one raises `FlowTensor.<name> is not supported; operate on .tensor explicitly`.

`destroy`, `backward_async`, `set_config`, `get_config`, `compile`, `in_place`, `scatter_`, `map_`, `log_`, `log2_`, `log10_`, `log1p_`.

When you need one of them, run it on the numeric projection, for example `t.tensor:log_()`.

**Finite-difference fallback.** A delegated method, and a custom operation without an `autograd` rule, uses **central finite differences** for gradients. Flow runs the numeric replay twice per element, slightly up and slightly down, to estimate the slope. This is correct enough for tests and slow for training. Give the operation an `autograd` rule for real training. To compare the finite-difference path with your analytic rules, set the debug flag `rawset(_G, "__lewaTorchFlowForceFD", true)`. It forces finite differences for general nodes.

**Dtype and mixed operands.** The element array has no dtype. The numeric projection is always a contiguous Float32 tensor. When a method needs the projection, normal LewaTorch dtype rules apply to the numbers. Plain LewaTorch tensors of any supported dtype are accepted as constant operands; Flow converts their numbers with `elementToNumber` and `elementConstructor` rules as needed.

## Read and write elements

These methods work on one element (`get`, `at`, `item`) or on the whole array (`to_table`, `to_tensor`, `set_`, `fill_`, `zero_`, `copy_`).

### get(indices)

**Use case:** Read one element by its coordinates.

`get` takes a list with one 1-based index per dimension and returns the element stored at that position.

```text
flowtensor:get(indices: {number}) -> T
```

```lua
local F = Flow.New("ex_get", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:get({ 2, 1 })) -- 3
```

:::warning[Gotchas]

- The list must have one index per dimension, or Flow raises `FlowTensor.get needs one index per dimension`.
- Each index must be a whole number inside the dimension, or Flow raises `FlowTensor.get index out of range`.
- Dimensions are 1-based. `{ 0, 1 }` is out of range.

:::

### at(index)

**Use case:** Read one element by its flat position in the element array.

`at` uses a flat 1-based row-major position. It does not check the bounds or the rank.

```text
flowtensor:at(index: number) -> T
```

```lua
local F = Flow.New("ex_at", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:at(3)) -- 3
```

:::tip[Tip]

- Use `get` with coordinates when you want a clear range error.

:::

:::warning[Gotcha]

- `at` has no bounds check. An index outside `1 .. t.numel` returns `nil`.

:::

### item()

**Use case:** Read the only element of a one-element FlowTensor.

`item` returns the element at position 1 when `numel` is exactly 1. Any other size raises `FlowTensor.item needs numel == 1`.

```text
flowtensor:item() -> T
```

```lua
local F = Flow.New("ex_item", {})
local t = F:new(5)
print(t:item()) -- 5
```

:::warning[Gotcha]

- `F:new(5)` has shape `{1}`, so `item` works. A two-element tensor raises.

:::

### to_table()

**Use case:** Read all elements as plain numbers in row-major order.

`to_table` returns a new flat array with one number per cell. Each element is read with `elementToNumber`. The result is a plain Lua table, not a FlowTensor.

```text
flowtensor:to_table() -> {number}
```

```lua
local F = Flow.New("ex_totable", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(table.concat(t:to_table(), " ")) -- 1 2 3 4
```

:::tip[Tip]

- It is the usual display helper in examples. It is not the place to change values.

:::

:::note[Note]

- `to_table` returns new numbers, not copies of your element tables.

:::

### to_tensor()

**Use case:** Get the numeric projection as a normal LewaTorch tensor.

`to_tensor` returns the cached Float32 tensor built from the elements. The first call builds and caches it; later calls return the same tensor until an in-place method clears the cache.

```text
flowtensor:to_tensor() -> Tensor
```

```lua
local F = Flow.New("ex_totensor", {})
local t = F:new({ 1, 2 })
local raw = t:to_tensor()
print(raw.dtype) -- LewaTorch.DType.Float32
print(table.concat(raw.shape, " ")) -- 2
```

:::tip[Tip]

- Use `to_tensor` when you need normal Tensor methods that Flow does not support, for example `raw:log_()`.

:::

:::note[Note]

- Changing the returned tensor does not change the FlowTensor elements.

:::

### set_(indices, value)

**Use case:** Write one element by its coordinates.

`set_` takes one 1-based index per dimension and a new value. A number value is built with `elementConstructor`. A table value is deep-copied before it is stored. It clears the cached projection. The method returns nothing.

```text
flowtensor:set_(indices: {number}, value: T | number) -> ()
```

```lua
local F = Flow.New("ex_set", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
t:set_({ 1, 2 }, 99)
print(table.concat(t:to_table(), " ")) -- 1 99 3 4
```

:::warning[Gotchas]

- A wrong index count raises `FlowTensor.set_ needs one index per dimension`. A bad index raises `FlowTensor.set_ index out of range`.
- `set_` does not check `requires_grad` or leaf status. Do not write into a tensor that is part of a graph.
- `set_` returns `()`, so it does not chain. `fill_` and `zero_` return the tensor.

:::

### fill_(value)

**Use case:** Write one value into every cell of a FlowTensor.

`fill_` stores `value` in every cell. A number is built with `elementConstructor`. Table values are deep-copied per cell. It clears the cached projection and returns the same tensor.

```text
flowtensor:fill_(value: T | number) -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_fill", {})
local t = F:new({ 1, 2, 3 })
t:fill_(7)
print(table.concat(t:to_table(), " ")) -- 7 7 7
```

:::warning[Gotcha]

- `fill_` does not check `requires_grad` or leaf status. Use it on buffers only.

:::

:::note[Note]

- The method returns the tensor, so `t:fill_(7):to_table()` also works.

:::

### zero_()

**Use case:** Write the flow's zero element into every cell.

`zero_` writes `config.zero`, or `elementConstructor(0)` when `zero` is not set. Table zeros are copied per cell. It clears the cached projection and returns the same tensor.

```text
flowtensor:zero_() -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_zero_", {})
local t = F:new({ 1, 2, 3 })
t:zero_()
print(table.concat(t:to_table(), " ")) -- 0 0 0
```

:::warning[Gotchas]

- `zero_` does not check `requires_grad` or leaf status. Use it on buffers only.
- `zero_` writes elements. `zero_grad` clears gradients. They are different methods.

:::

### copy_(src)

**Use case:** Copy all elements from another FlowTensor or a normal tensor into this one.

`copy_` copies elements from a FlowTensor of the same flow, or converts a normal tensor's numbers into elements with `elementConstructor` rules. The source must have the same number of elements. Table elements are deep-copied. It clears the cached projection and returns the same tensor.

```text
flowtensor:copy_(src: FlowTensor<T> | Tensor) -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_copy", {})
local t = F:new({ 1, 2 })
local src = F:new({ 7, 8 })
t:copy_(src)
print(table.concat(t:to_table(), " ")) -- 7 8
```

:::warning[Gotchas]

- A count mismatch raises `FlowTensor.copy_: numel mismatch`.
- A source that is neither a FlowTensor nor a tensor-like value raises `FlowTensor.copy_ needs a tensor source, got <type>`.
- A FlowTensor source from another flow raises `FlowTensor: flow mismatch`.
- `copy_` does not check `requires_grad` or leaf status. Use it on buffers only.

:::

## Copy, flags, and gradients

These methods control the tensor object itself: copies, gradient flags, and backward.

### clone()

**Use case:** Make an independent copy of a FlowTensor with the same elements and flag.

`clone` creates a new leaf tensor of the same shape. It deep-copies every element. The copy keeps the `requires_grad` flag of the source.

```text
flowtensor:clone() -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_clone", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
local c = t:clone()
print(table.concat(c.shape, " ")) -- 2 2
print(table.concat(c:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotcha]

- `clone` copies table elements. `detach` does not; it shares element tables.

:::

:::note[Note]

- The clone is a leaf with no connection to the source graph, but its `requires_grad` flag matches the source.

:::

### detach()

**Use case:** Make a new leaf tensor that has no gradient history.

`detach` creates a new leaf with `requires_grad = false` and an empty parent list. It copies the element array but shares the element tables (a shallow copy). The result does not connect to the source graph.

```text
flowtensor:detach() -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_detach", {})
local w = F:new({ 1, 2 }, { 2 }, true)
local d = w:detach()
print(w.requires_grad, d.requires_grad) -- true false
```

:::warning[Gotcha]

- `detach` shares table elements with the source. Changing a table element in one tensor changes the other. Use `clone` for a deep copy.

:::

:::note[Note]

- `detach` clears the graph link but not the values.

:::

### shape_of()

**Use case:** Read the shape as a table without using the field name.

`shape_of` returns `self.shape`, a table with the size of each dimension.

```text
flowtensor:shape_of() -> {number}
```

```lua
local F = Flow.New("ex_shapeof", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(table.concat(t:shape_of(), " ")) -- 2 2
```

:::note[Note]

- `t.shape` returns the same table. Most code reads the field directly.

:::

### requires_grad_(flag)

**Use case:** Turn gradient tracking on or off for one tensor.

`requires_grad_` sets the flag to `flag AND (config.differentiable ~= false)` and returns the same tensor. With `differentiable = false`, the flag stays `false` and the method does not raise.

```text
flowtensor:requires_grad_(flag: boolean) -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_reqgrad", {})
local t = F:new({ 1, 2 })
print(t:requires_grad_(true).requires_grad) -- true
print(t:requires_grad_(false).requires_grad) -- false
```

:::tip[Tip]

- It works on any tensor, including an operation result. Set the flag before you build graph operations so the new nodes record the graph.

:::

:::warning[Gotcha]

- On a non-differentiable flow, a `true` argument keeps the flag `false`. It does not raise.

:::

### zero_grad()

**Use case:** Remove stored gradients from a FlowTensor.

`zero_grad` sets `self.grad = nil`. It does not change `requires_grad` or the values.

```text
flowtensor:zero_grad() -> ()
```

```lua
local F = Flow.New("ex_zerograd", {})
local w = F:new({ 1, 2 }, { 2 }, true)
w:sum():backward()
w:zero_grad()
print(w.grad == nil) -- true
```

:::warning[Gotchas]

- `backward` replaces the gradient on every node that requires grad and has a path to the loss. It does not add to old gradients. `zero_grad` is optional for correctness. It helps free memory and prevents reading a stale gradient from an earlier graph.
- `zero_grad` clears grads. `zero_` clears values. They are different methods.

:::

### retain_grad()

**Use case:** Keep gradients on this tensor.

On a FlowTensor, every node with `requires_grad = true` already keeps its gradient after `backward`. `retain_grad` returns the same tensor and does nothing else.

```text
flowtensor:retain_grad() -> FlowTensor<T>
```

```lua
local F = Flow.New("ex_retain", {})
local t = F:new({ 1, 2 }, { 2 }, true)
print(t:retain_grad() == t) -- true
```

:::note[Note]

- Calling it is harmless. It exists so code written for normal tensors keeps working.

:::

### backward()

**Use case:** Compute gradients for every tensor in the graph that requires gradients.

`backward` starts from this tensor with a seed of `one` in every cell. It walks the graph backward, applies each operation's rule, adds contributions at joins, and stores a FlowTensor in `.grad` on every node that has `requires_grad = true`. The output can have any shape: Flow seeds every cell with `config.one`, so you can call `backward` on a tensor with many elements.

```text
flowtensor:backward() -> ()
```

```lua
local F = Flow.New("ex_backward", {})
local w = F:new({ 1, 2 }, { 2 }, true)
local loss = w:sum()
loss:backward()
print(table.concat(w.grad:to_table(), " ")) -- 1 1
```

:::tip[Tip]

- `.grad` is a FlowTensor of the same flow. Read it with `:get`, `:to_table`, or `.tensor`.

:::

:::warning[Gotchas]

- `backward` replaces `.grad` on nodes in this graph. A node that is not in the new graph keeps its older `.grad` until you clear it with `zero_grad`.
- A graph node that does not require grad gets no `.grad`. Set `requires_grad = true` at creation (third argument of `new`, `zeros`, `ones`, or `full`) before you build the graph.

:::

:::note[Note]

- The seed is `config.one` in every cell. For a mean loss, the gradient already contains the division by the number of elements.

:::

## Element math methods

The native element math methods use your element operations and have analytic gradients. `pow` takes a number exponent. `clamp` takes two numbers. `:op` runs a named custom operation from `config.operations`.

### add(other)

**Use case:** Add a number, a normal tensor, or a same-flow FlowTensor to each element.

`add` broadcasts the right operand to the shape of `self`. Elements are combined with `operations.add` when it exists, otherwise with the number fallback or an enabled metamethod.

```text
flowtensor:add(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_add", {})
local a = F:new({ 1, 2, 3 })
local out = a:add(10)
print(table.concat(out:to_table(), " ")) -- 11 12 13
```

:::warning[Gotchas]

- Broadcasting requires matching shapes from the right, or a size of `1` on one side.
- A FlowTensor from a different flow raises `FlowTensor: flow mismatch (operands come from different Flow definitions)`.

:::

### sub(other)

**Use case:** Subtract a number, a normal tensor, or a same-flow FlowTensor from each element.

`sub` broadcasts the right operand to the shape of `self`. Elements combine with `operations.sub` when it exists, otherwise with the number fallback or an enabled metamethod.

```text
flowtensor:sub(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_sub", {})
local a = F:new({ 10, 20 })
local out = a:sub(5)
print(table.concat(out:to_table(), " ")) -- 5 15
```

:::note[Note]

- Shapes broadcast from the right, like normal tensor math.

:::

### mul(other)

**Use case:** Multiply each element by a number, a normal tensor, or a same-flow FlowTensor.

`mul` is elementwise multiplication. It broadcasts the right operand to the shape of `self`. Elements combine with `operations.mul` when it exists, otherwise with the number fallback or an enabled metamethod.

```text
flowtensor:mul(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_mul", {})
local a = F:new({ 2, 3 })
local out = a:mul(4)
print(table.concat(out:to_table(), " ")) -- 8 12
```

:::tip[Tip]

- `mul` is elementwise. Use `matmul` for a matrix product.

:::

### div(other)

**Use case:** Divide each element by a number, a normal tensor, or a same-flow FlowTensor.

`div` broadcasts the right operand to the shape of `self`. Elements combine with `operations.div` when it exists, otherwise with the number fallback or an enabled metamethod.

```text
flowtensor:div(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_div", {})
local a = F:new({ 8, 12 })
local out = a:div(4)
print(table.concat(out:to_table(), " ")) -- 2 3
```

:::note[Note]

- Division by zero follows your `operations.div` or the number fallback.

:::

### neg()

**Use case:** Negate every element.

`neg` applies the unary negation to each element. It uses `operations.neg` when it exists, otherwise the number fallback or an enabled unary minus metamethod.

```text
flowtensor:neg(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_neg", {})
local a = F:new({ 1, -2 })
print(table.concat(a:neg():to_table(), " ")) -- -1 2
```

:::note[Note]

- `neg` is the method form of the unary `-` operator.

:::

### abs()

**Use case:** Replace every element with its absolute value.

`abs` applies absolute value to each element with `operations.abs` when it exists, otherwise the number fallback.

```text
flowtensor:abs(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_abs", {})
local a = F:new({ -2, 0, 3 })
print(table.concat(a:abs():to_table(), " ")) -- 2 0 3
```

:::tip[Tip]

- For a custom element type, define `operations.abs` if the number fallback is not what you want.

:::

### sqrt()

**Use case:** Take the square root of every element.

`sqrt` uses `operations.sqrt` when it exists, otherwise the number fallback.

```text
flowtensor:sqrt(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_sqrt", {})
local a = F:new({ 4, 9 })
print(table.concat(a:sqrt():to_table(), " ")) -- 2 3
```

:::warning[Gotcha]

- The square root of a negative number gives NaN in the number fallback.

:::

### exp()

**Use case:** Raise `e` to the power of every element.

`exp` uses `operations.exp` when it exists, otherwise the number fallback.

```text
flowtensor:exp(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_exp", {})
local a = F:new({ 0 })
print(table.concat(a:exp():to_table(), " ")) -- 1
```

:::tip[Tip]

- For a custom element type, define `operations.exp` if the number fallback loses the element meaning.

:::

### log()

**Use case:** Take the natural logarithm of every element.

`log` uses `operations.log` when it exists, otherwise the number fallback.

```text
flowtensor:log(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_log", {})
local a = F:new({ 1 })
print(table.concat(a:log():to_table(), " ")) -- 0
```

:::warning[Gotcha]

- `log` has no base argument on a FlowTensor. Use the number fallback for the natural log, or define `operations.log` for another base.

:::

### tanh()

**Use case:** Apply the hyperbolic tangent to every element.

`tanh` uses `operations.tanh` when it exists, otherwise the number fallback. Values map to the range from `-1` to `1`.

```text
flowtensor:tanh(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_tanh", {})
local a = F:new({ 0 })
print(table.concat(a:tanh():to_table(), " ")) -- 0
```

:::note[Note]

- The tanh backward rule is analytic for number flows and uses the element operations.

:::

### sin()

**Use case:** Take the sine of every element in radians.

`sin` uses `operations.sin` when it exists, otherwise the number fallback.

```text
flowtensor:sin(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_sin", {})
local a = F:new({ 0 })
print(table.concat(a:sin():to_table(), " ")) -- 0
```

:::warning[Gotcha]

- Inputs are radians, not degrees.

:::

### cos()

**Use case:** Take the cosine of every element in radians.

`cos` uses `operations.cos` when it exists, otherwise the number fallback.

```text
flowtensor:cos(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_cos", {})
local a = F:new({ 0 })
print(table.concat(a:cos():to_table(), " ")) -- 1
```

:::warning[Gotcha]

- Inputs are radians, not degrees.

:::

### sigmoid()

**Use case:** Map every element to a number between 0 and 1.

`sigmoid` uses `operations.sigmoid` when it exists, otherwise the number fallback `1 / (1 + exp(-x))`.

```text
flowtensor:sigmoid(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_sigmoid", {})
local a = F:new({ 0 })
print(table.concat(a:sigmoid():to_table(), " ")) -- 0.5
```

:::tip[Tip]

- For a custom element type, define `operations.sigmoid` when the number fallback is not the right map.

:::

### relu()

**Use case:** Keep positive elements and replace negative elements with zero.

`relu` uses `operations.relu` when it exists, otherwise the number fallback: values above zero stay, other values become `elementConstructor(0)`.

```text
flowtensor:relu(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_relu", {})
local a = F:new({ -1, 0, 2 })
print(table.concat(a:relu():to_table(), " ")) -- 0 0 2
```

:::note[Note]

- The value at zero stays zero.

:::

### sign()

**Use case:** Replace every element with `-1`, `0`, or `1`.

`sign` uses `operations.sign` when it exists, otherwise the number fallback. It returns `-1` for negative values, `1` for positive values, and `0` for zero.

```text
flowtensor:sign(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_sign", {})
local a = F:new({ -3, 0, 5 })
print(table.concat(a:sign():to_table(), " ")) -- -1 0 1
```

:::warning[Gotcha]

- The gradient of sign is zero almost everywhere. For training, use a smooth function instead.

:::

### floor()

**Use case:** Round every element down to the nearest whole number.

`floor` uses `operations.floor` when it exists, otherwise the number fallback.

```text
flowtensor:floor(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_floor", {})
local a = F:new({ 1.7, -1.2 })
print(table.concat(a:floor():to_table(), " ")) -- 1 -2
```

:::warning[Gotcha]

- `floor` rounds toward negative infinity. `trunc` is not provided on Flow; use the projection if you need truncation toward zero.

:::

### ceil()

**Use case:** Round every element up to the nearest whole number.

`ceil` uses `operations.ceil` when it exists, otherwise the number fallback.

```text
flowtensor:ceil(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_ceil", {})
local a = F:new({ 1.2, -1.7 })
print(table.concat(a:ceil():to_table(), " ")) -- 2 -1
```

:::note[Note]

- `ceil` rounds toward positive infinity.

:::

### round()

**Use case:** Round every element to the nearest whole number, with halves rounded up.

`round` uses `operations.round` when it exists, otherwise the number fallback `floor(x + 0.5)`. Halves go up, so `-1.5` becomes `-1`.

```text
flowtensor:round(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_round", {})
local a = F:new({ 1.4, 2.6, -1.5 })
print(table.concat(a:round():to_table(), " ")) -- 1 3 -1
```

:::warning[Gotcha]

- `round` takes no digits argument on a FlowTensor. It rounds to whole numbers.

:::

### square()

**Use case:** Multiply every element by itself.

`square` uses `operations.square` when it exists, otherwise the number fallback `x * x`.

```text
flowtensor:square(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_square", {})
local a = F:new({ 3 })
print(table.concat(a:square():to_table(), " ")) -- 9
```

:::note[Note]

- `x ^ 2` and `square` give the same result for numbers.

:::

### reciprocal()

**Use case:** Replace every element with `1 / x`.

`reciprocal` uses `operations.reciprocal` when it exists, otherwise the number fallback `1 / x`.

```text
flowtensor:reciprocal(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_reciprocal", {})
local a = F:new({ 4, 0.5 })
print(table.concat(a:reciprocal():to_table(), " ")) -- 0.25 2
```

:::warning[Gotcha]

- A zero element gives infinity in the number fallback.

:::

### pow(exponent)

**Use case:** Raise every element to a number power.

`pow` uses `operations.pow(a, exponent)` when it exists, otherwise the number fallback `a ^ exponent`. The exponent must be a number; any other type raises `FlowTensor pow needs a number exponent`.

```text
flowtensor:pow(exponent: number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_pow", {})
local a = F:new({ 2, 3 })
print(table.concat(a:pow(2):to_table(), " ")) -- 4 9
```

:::warning[Gotcha]

- A tensor exponent is not supported. Use `mul` with another tensor for elementwise powers you build yourself.

:::

### clamp(lo, hi)

**Use case:** Limit every element to the range from `lo` to `hi`.

`clamp` takes two plain number bounds. It uses `operations.clamp(a, lo, hi)` when it exists, otherwise the number fallback with `math.clamp`.

```text
flowtensor:clamp(lo: number, hi: number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_clamp", {})
local a = F:new({ -1, 0.5, 3 })
print(table.concat(a:clamp(0, 2):to_table(), " ")) -- 0 0.5 2
```

:::warning[Gotcha]

- Both bounds are required and must be numbers.

:::

:::note[Note]

- A custom `operations.clamp` receives three arguments: `(a, lo, hi)`.

:::

### add_(other)

**Use case:** Add another value into this tensor in place.

`add_` adds a number, a same-flow FlowTensor, or a normal tensor to each element and writes the results into `self.elements`. The operand must have exactly the same number of elements; broadcasting is not supported. It clears the cached projection and returns the same tensor.

```text
flowtensor:add_(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_add_", {})
local a = F:new({ 1, 2, 3 })
a:add_(1)
print(table.concat(a:to_table(), " ")) -- 2 3 4
```

:::warning[Gotchas]

- `add_` raises `add_: in-place is not allowed on a requires_grad tensor` when the tensor requires grad.
- It raises `add_: in-place is only allowed on a leaf tensor` when the tensor is an operation result.
- An operand with a different element count raises `FlowTensor: in-place operand numel mismatch`. A flow mismatch raises `FlowTensor: flow mismatch`.

:::

### sub_(other)

**Use case:** Subtract another value from this tensor in place.

`sub_` subtracts a number, a same-flow FlowTensor, or a normal tensor from each element and writes the results into `self.elements`. The operand must have the same element count. It clears the cached projection and returns the same tensor.

```text
flowtensor:sub_(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_sub_", {})
local a = F:new({ 5, 6 })
a:sub_(1)
print(table.concat(a:to_table(), " ")) -- 4 5
```

:::warning[Gotcha]

- In-place rules are the same as for `add_`: no `requires_grad`, must be a leaf, equal element count, same flow.

:::

### mul_(other)

**Use case:** Multiply this tensor by another value in place.

`mul_` multiplies each element by a number, a same-flow FlowTensor, or a normal tensor and writes the results into `self.elements`. The operand must have the same element count. It clears the cached projection and returns the same tensor.

```text
flowtensor:mul_(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_mul_", {})
local a = F:new({ 2, 3 })
a:mul_(2)
print(table.concat(a:to_table(), " ")) -- 4 6
```

:::warning[Gotcha]

- In-place rules are the same as for `add_`: no `requires_grad`, must be a leaf, equal element count, same flow.

:::

### div_(other)

**Use case:** Divide this tensor by another value in place.

`div_` divides each element by a number, a same-flow FlowTensor, or a normal tensor and writes the results into `self.elements`. The operand must have the same element count. It clears the cached projection and returns the same tensor.

```text
flowtensor:div_(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_div_", {})
local a = F:new({ 8, 12 })
a:div_(4)
print(table.concat(a:to_table(), " ")) -- 2 3
```

:::warning[Gotcha]

- In-place rules are the same as for `add_`: no `requires_grad`, must be a leaf, equal element count, same flow.

:::

### op(name, ...)

**Use case:** Call a named custom operation from `config.operations` on this tensor.

`op` looks up `name` in `config.operations`. Without extra arguments, it runs the function on each element. With one extra argument, it runs a binary operation with the other operand: a number is built with `elementConstructor`, a same-flow FlowTensor or normal tensor is broadcast, and any other value is used as a constant. A missing operation raises `Flow: operation '<name>' is not defined`.

```text
flowtensor:op(name: string, ...: T): FlowTensor<T>
```

```lua
local F = Flow.New("ex_op", {
    operations = {
        conj = function(a) return -a end,
    },
})
local a = F:new({ 1, 2 })
print(table.concat(a:op("conj"):to_table(), " ")) -- -1 -2
```

:::note[Notes]

- A custom unary operation called with `op(name)` gets analytic backward when you add an `autograd[name]` rule of the form `(grad, a) -> ga`.
- Broadcasting and flow-mismatch checks are the same as for `add`.

:::

The methods `neg`, `abs`, `sqrt`, `exp`, `log`, `tanh`, `sin`, `cos`, `sigmoid`, `relu`, `sign`, `floor`, `ceil`, `round`, `square`, and `reciprocal` are native and follow the same element rules as `add`, `sub`, `mul`, and `div` for operand shapes. Each one has its own subsection above.

## Shape and layout methods

Shape methods change the shape or view of the elements. `reshape`, `view`, `flatten`, `squeeze`, `unsqueeze`, `transpose`, `t`, `permute`, and `narrow` are native and use exact gradient maps. The others in this section are delegated to the numeric projection.

### reshape(shape)

**Use case:** Give a FlowTensor a new shape without changing its elements.

`reshape` takes a shape table and returns a new FlowTensor with the same elements in the same flat order. One entry may be `-1`; Flow fills it so the total count matches. The method is native and the gradient passes through unchanged.

```text
flowtensor:reshape(shape: {number}): FlowTensor<T>
```

```lua
local F = Flow.New("ex_reshape", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
local out = t:reshape({ 4 })
print(table.concat(out.shape, " ")) -- 4
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotchas]

- Two `-1` entries raise `FlowTensor.reshape: more than one -1`.
- An entry that is `0` or negative (except `-1`) raises `FlowTensor.reshape: dims must be positive or -1`.
- A total count that does not match raises `FlowTensor.reshape numel mismatch`.
- A wrong wildcard raises `FlowTensor.reshape: cannot infer dim`.

:::

### view(shape)

**Use case:** Make a new shape view of the same values.

On a FlowTensor, `view` is delegated: Flow reshapes the numeric projection, then wraps the numbers back as elements. The result has the requested shape and a fresh element array.

```text
flowtensor:view(shape: {number}): FlowTensor<T>
```

```lua
local F = Flow.New("ex_view", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
local out = t:view({ 4 })
print(table.concat(out.shape, " ")) -- 4
```

:::tip[Tip]

- Use `reshape` for a native shape change with an exact gradient. Use `view` only when you need the Tensor name.

:::

:::note[Note]

- The new tensor does not share the element array with the source.

:::

### flatten(startDim?, endDim?)

**Use case:** Merge a range of dimensions into one dimension.

`flatten` merges dimensions from `startDim` to `endDim` (inclusive, 1-based) into one dimension. The defaults are `1` and the last dimension. Negative dimensions count from the end. The method is native and uses `reshape` internally.

```text
flowtensor:flatten(startDim: number?, endDim: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_flatten", {})
local t = F:new({ {{1, 2}, {3, 4}}, {{5, 6}, {7, 8}} }, { 2, 2, 2 })
local out = t:flatten(1, 2)
print(table.concat(out.shape, " ")) -- 4 2
```

:::warning[Gotcha]

- Bad dimensions raise `FlowTensor.flatten: bad dims`.

:::

:::note[Note]

- With no arguments, `flatten()` flattens every dimension into one.

:::

### squeeze(dim?)

**Use case:** Remove dimensions of size `1`.

`squeeze(dim)` removes the given dimension when its size is `1`. With no argument, it removes every size-1 dimension. Negative dimensions count from the end. The method is native and uses `reshape` internally.

```text
flowtensor:squeeze(dim: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_squeeze", {})
local t = F:new({ { 1, 2 } })
print(table.concat(t.shape, " ")) -- 1 2
local out = t:squeeze()
print(table.concat(out.shape, " ")) -- 2
```

:::note[Notes]

- `squeeze(dim)` on a dimension whose size is not `1` leaves the shape unchanged.
- If every dimension has size `1`, `squeeze()` gives a 0-D tensor with shape `{}`.

:::

### unsqueeze(dim)

**Use case:** Add a new dimension of size `1` at a position you choose.

`unsqueeze(dim)` inserts a size-1 dimension at `dim`. The position may be from `1` to `ndim + 1`. A negative position counts from the end of the new shape. The method is native.

```text
flowtensor:unsqueeze(dim: number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_unsqueeze", {})
local t = F:new({ 1, 2 })
print(table.concat(t:unsqueeze(1).shape, " ")) -- 1 2
```

:::warning[Gotcha]

- A position outside the valid range raises `FlowTensor.unsqueeze: bad dim`.

:::

### transpose(dim0, dim1)

**Use case:** Swap two dimensions of a tensor.

`transpose` swaps dimensions `dim0` and `dim1`. Both must be 1-based numbers between `1` and `ndim`, and they must differ. The method is native. It copies elements into the new order.

```text
flowtensor:transpose(dim0: number, dim1: number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_transpose", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
local out = t:transpose(1, 2)
print(table.concat(out:to_table(), " ")) -- 1 3 2 4
```

:::warning[Gotcha]

- Bad or equal dimensions raise `FlowTensor.transpose: bad dims`.

:::

:::note[Note]

- For a 2-D tensor, `t()` is the short form for `transpose(1, 2)`.

:::

### t()

**Use case:** Transpose a 2-D tensor.

`t` swaps the two dimensions of a 2-D FlowTensor. Calling it on a tensor whose rank is not `2` raises `FlowTensor.t needs a 2D tensor`.

```text
flowtensor:t(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_t", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(table.concat(t:t():to_table(), " ")) -- 1 3 2 4
```

:::tip[Tip]

- For higher ranks, use `transpose(dim0, dim1)` or `permute(order)`.

:::

### permute(order)

**Use case:** Reorder all dimensions of a tensor in one step.

`permute` takes a list that names the new order of the old dimensions. The list must contain each dimension number from `1` to `ndim` exactly once. The method is native.

```text
flowtensor:permute(order: {number}): FlowTensor<T>
```

```lua
local F = Flow.New("ex_permute", {})
local t = F:new({ {{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}} }, { 2, 2, 3 })
print(table.concat(t.shape, " ")) -- 2 2 3
print(table.concat(t:permute({ 3, 1, 2 }).shape, " ")) -- 3 2 2
```

:::warning[Gotchas]

- A wrong list length raises `FlowTensor.permute: order length mismatch`.
- A missing, repeated, or out-of-range dimension raises `FlowTensor.permute: order must be a permutation of 1..ndim`.
- Dimensions are 1-based.

:::

### expand(shape)

**Use case:** Broadcast a tensor to a larger shape without copying the source elements first.

`expand` is delegated. Flow expands the numeric projection to the requested shape and wraps the numbers back as elements. A dimension of size `1` can expand to any size. The new shape must line up from the right.

```text
flowtensor:expand(shape: {number}): FlowTensor<T>
```

```lua
local F = Flow.New("ex_expand", {})
local t = F:new({ 1, 2 })
local out = t:expand({ 3, 2 })
print(table.concat(out.shape, " ")) -- 3 2
print(table.concat(out:to_table(), " ")) -- 1 2 1 2 1 2
```

:::warning[Gotcha]

- Flow uses the normal Tensor expansion rules. Shapes that do not line up raise the Tensor broadcast error.

:::

:::note[Note]

- The result is a new FlowTensor with its own elements and no gradient link to the source.

:::

### repeat_tensor(repeats)

**Use case:** Tile a tensor several times.

`repeat_tensor` is delegated. The `repeats` list gives one repeat count per dimension. The result has the tiled values in a new FlowTensor.

```text
flowtensor:repeat_tensor(repeats: {number}): FlowTensor<T>
```

```lua
local F = Flow.New("ex_repeat", {})
local t = F:new({ 1, 2 })
local out = t:repeat_tensor({ 2 })
print(table.concat(out:to_table(), " ")) -- 1 2 1 2
```

:::note[Note]

- Tiling is a numeric projection method. The result is a fresh FlowTensor.

:::

### narrow(dim, start, length)

**Use case:** Take a short slice along one dimension.

`narrow` keeps `length` entries along `dim`, starting at `start`. `start` is 1-based. `dim` may be negative; it counts from the end. The method is native and uses exact gradients.

```text
flowtensor:narrow(dim: number, start: number, length: number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_narrow", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
local out = t:narrow(2, 1, 1)
print(table.concat(out.shape, " ")) -- 2 1
print(table.concat(out:to_table(), " ")) -- 1 3
```

:::warning[Gotchas]

- A bad dimension raises `FlowTensor.narrow: bad dim`.
- A range outside the dimension raises `FlowTensor.narrow: range out of bounds`. Use `start >= 1`, `length >= 0`, and `start + length - 1 <= size`.

:::

### select(dim, index)

**Use case:** Pick one slice along a dimension and drop that dimension.

`select` is delegated. It takes index `index` along `dim` and returns a FlowTensor with that dimension removed.

```text
flowtensor:select(dim: number, index: number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_select", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
local row = t:select(1, 2)
print(table.concat(row.shape, " ")) -- 2
print(table.concat(row:to_table(), " ")) -- 3 4
```

:::warning[Gotcha]

- Indices are 1-based. The result is a new FlowTensor from the projection.

:::

### chunk(chunks, dim)

**Use case:** Split a tensor into a fixed number of near-equal parts along one dimension.

`chunk` is delegated. It returns a table of FlowTensors. Each part is a contiguous slice along `dim`. Parts near the front can be larger when the size does not divide evenly.

```text
flowtensor:chunk(chunks: number, dim: number): {FlowTensor<T>}
```

```lua
local F = Flow.New("ex_chunk", {})
local t = F:new({ 1, 2, 3, 4, 5 })
local parts = t:chunk(2, 1)
print(#parts) -- 2
print(table.concat(parts[2]:to_table(), " ")) -- 4 5
```

:::warning[Gotchas]

- The result is a Luau table of FlowTensors, not one FlowTensor. Use `#parts` and index each part.
- `dim` is required.

:::

### split(size, dim)

**Use case:** Split a tensor into pieces of at most `size` along one dimension.

`split` is delegated. It returns a table of FlowTensors. The last part can be smaller when the dimension does not divide evenly.

```text
flowtensor:split(size: number, dim: number): {FlowTensor<T>}
```

```lua
local F = Flow.New("ex_split", {})
local t = F:new({ 1, 2, 3, 4, 5 })
local parts = t:split(2, 1)
print(#parts) -- 3
print(table.concat(parts[3]:to_table(), " ")) -- 5
```

:::tip[Tip]

- Use `chunk` when you want a fixed count of parts. Use `split` when you want a maximum part size.

:::

### cat(others, dim)

**Use case:** Join several FlowTensors end to end along an existing dimension.

`cat` is delegated. It joins `self` with each FlowTensor in `others` along `dim`. All inputs must share the same flow and the other dimensions; the joined dimension adds up. Normal LewaTorch tensors can appear in `others`.

```text
flowtensor:cat(others: {FlowTensor<T> | Tensor}, dim: number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_cat", {})
local a = F:new({ 1, 2 })
local b = F:new({ 3, 4 })
local out = a:cat({ b }, 1)
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotcha]

- FlowTensors from a different flow raise the Tensor flow mismatch error during projection.

:::

:::note[Note]

- The result is a new FlowTensor.

:::

### stack(others, dim)

**Use case:** Join several FlowTensors along a new dimension.

`stack` is delegated. It creates a new dimension at `dim` and places `self` and the tensors in `others` along it. All inputs must have the same shape.

```text
flowtensor:stack(others: {FlowTensor<T> | Tensor}, dim: number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_stack", {})
local a = F:new({ 1, 2 })
local b = F:new({ 3, 4 })
local out = a:stack({ b }, 1)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::note[Note]

- `stack` adds a dimension. `cat` uses an existing dimension.

:::

### contiguous()

**Use case:** Get a contiguous version of the tensor.

`contiguous` is delegated. The numeric projection is always contiguous, so Flow builds a fresh FlowTensor from that projection with the same shape.

```text
flowtensor:contiguous(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_contig", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
local out = t:contiguous()
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::note[Note]

- The result is a new FlowTensor, not the same object.

:::

### is_contiguous()

**Use case:** Ask whether the tensor layout is contiguous.

`is_contiguous` is delegated. For a FlowTensor the answer is `true`: the projection is always contiguous.

```text
flowtensor:is_contiguous(): boolean
```

```lua
local F = Flow.New("ex_iscontig", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:is_contiguous()) -- true
```

:::note[Note]

- The method returns a plain boolean, not a FlowTensor.

:::

### size(dim?)

**Use case:** Read the size of one dimension.

`size` is delegated to the numeric projection. Pass a 1-based dimension number to get that dimension's size.

```text
flowtensor:size(dim: number?): number
```

```lua
local F = Flow.New("ex_size", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:size(1), t:size(2)) -- 2 2
```

:::tip[Tip]

- The result is a plain number. Use `t.shape` to get every dimension at once.

:::

### is_same_shape(other)

**Use case:** Check whether two FlowTensors have exactly the same shape.

`is_same_shape` is delegated. It returns `true` when both tensors have the same rank and the same size in every dimension.

```text
flowtensor:is_same_shape(other: FlowTensor<T>): boolean
```

```lua
local F = Flow.New("ex_issame", {})
local a = F:new({ { 1, 2 }, { 3, 4 } })
local b = F:new({ { 5, 6 }, { 7, 8 } })
print(a:is_same_shape(b)) -- true
```

:::warning[Gotcha]

- It compares shapes only, not values. It returns a plain boolean.

:::

## Reductions and selection

A reduction turns many elements into fewer. With no `dim`, a native reduction such as `sum`, `mean`, `max`, or `min` returns shape `{1}`. With a `dim`, Flow removes that dimension (or keeps it as size `1` when `keepdim = true`). A `dim` can be one number or a list of numbers; negative dims count from the end. `var`, `std`, `norm`, `softmax`, and `logsumexp` work on the numeric values through `elementToNumber`.

### sum(dim?, keepdim?)

**Use case:** Add every element, or add along chosen dimensions.

`sum` is native. With no `dim`, it adds all elements with your `add` operation and returns shape `{1}`. With `dim`, it adds along the listed dimensions. `keepdim` keeps the reduced dimensions with size `1`.

```text
flowtensor:sum(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_sum", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(table.concat(t:sum():to_table(), " ")) -- 10
print(table.concat(t:sum(1):to_table(), " ")) -- 4 6
```

:::warning[Gotcha]

- A bad dimension raises `FlowTensor: dim out of range`. A repeated dimension raises `FlowTensor: duplicate dim`.

:::

:::note[Note]

- `sum(dim)` uses your `add` operation. For a non-number element type, the result stays in your element type.

:::

### mean(dim?, keepdim?)

**Use case:** Average all elements, or average along chosen dimensions.

`mean` is native. It adds elements with `add`, then divides by the count using `elementToNumber` and `elementConstructor`. With no `dim`, the result has shape `{1}`.

```text
flowtensor:mean(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_mean", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(string.format("%.1f", t:mean():to_table()[1])) -- 2.5
```

:::warning[Gotcha]

- The division uses the number projection, so a struct element must support `elementToNumber`.

:::

:::note[Note]

- For an empty tensor, the result is `elementConstructor(0)`. For a non-empty tensor, the sum starts from the first element.

:::

### prod(dim?, keepdim?)

**Use case:** Multiply every element, or multiply along chosen dimensions.

`prod` is delegated to the numeric projection. The result is a FlowTensor with the normal Tensor reduction shape rules.

```text
flowtensor:prod(dim: number?, keepdim: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_prod", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(table.concat(t:prod():to_table(), " ")) -- 24
```

:::tip[Tip]

- Define `operations.mul` for element-aware products, or combine `mul` and `sum` yourself.

:::

:::warning[Gotcha]

- The product runs on the projected numbers, not on your element operations. Gradients use finite differences.

:::

### max(dim?, keepdim?)

**Use case:** Find the largest value, or the largest value along chosen dimensions.

`max` is native. It compares elements with `elementToNumber`. With no `dim`, it returns shape `{1}` and one element. With `dim`, it returns one element per output cell. It returns values only, not indices.

```text
flowtensor:max(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_max", {})
local t = F:new({ { 1, 5 }, { 3, 2 } })
print(table.concat(t:max():to_table(), " ")) -- 5
print(table.concat(t:max(2):to_table(), " ")) -- 5 3
```

:::tip[Tip]

- For indices, use `argmax`. `max` does not return a second value on Flow.

:::

:::warning[Gotcha]

- An empty tensor raises `FlowTensor.max needs at least one element`.

:::

:::note[Note]

- The gradient goes only to the cell that held the largest value.

:::

### min(dim?, keepdim?)

**Use case:** Find the smallest value, or the smallest value along chosen dimensions.

`min` is native. It compares elements with `elementToNumber`. With no `dim`, it returns shape `{1}`. With `dim`, it returns one element per output cell. It returns values only, not indices.

```text
flowtensor:min(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_min", {})
local t = F:new({ { 1, 5 }, { 3, 2 } })
print(table.concat(t:min():to_table(), " ")) -- 1
print(table.concat(t:min(2):to_table(), " ")) -- 1 2
```

:::tip[Tip]

- For indices, use `argmin`.

:::

:::warning[Gotcha]

- An empty tensor raises `FlowTensor.min needs at least one element`.

:::

### argmax(dim?, keepdim?)

**Use case:** Find the position of the largest value along one dimension.

`argmax` is native. It compares elements with `elementToNumber` and returns the 1-based coordinate of the largest value along `dim`, wrapped as an element with `elementConstructor`. The result has `requires_grad = false`. The `dim` is required and must be one dimension.

```text
flowtensor:argmax(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_argmax", {})
local t = F:new({ { 1, 5 }, { 3, 2 } })
print(table.concat(t:argmax(1):to_table(), " ")) -- 2 1
```

:::warning[Gotcha]

- No `dim` raises `FlowTensor.argmax needs a dim`. More than one dimension raises `FlowTensor.argmax takes one dim`.

:::

:::note[Notes]

- The values in the result are indices built with `elementConstructor`. For a non-number element type, `elementConstructor(2)` gives the index element.
- Ties keep the first position that held the best value.

:::

### argmin(dim?, keepdim?)

**Use case:** Find the position of the smallest value along one dimension.

`argmin` is native. It compares elements with `elementToNumber` and returns the 1-based coordinate of the smallest value along `dim`, wrapped with `elementConstructor`. The result has `requires_grad = false`.

```text
flowtensor:argmin(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_argmin", {})
local t = F:new({ { 1, 5 }, { 3, 2 } })
print(table.concat(t:argmin(1):to_table(), " ")) -- 1 2
```

:::warning[Gotcha]

- No `dim` raises `FlowTensor.argmin needs a dim`. More than one dimension raises `FlowTensor.argmin takes one dim`.

:::

### var(dim?, keepdim?, unbiased?)

**Use case:** Measure how spread out the values are around their mean.

`var` is native. It computes the mean of the squared distance from the mean. The default divides by the count (population variance). Pass `unbiased = true` to divide by `count - 1` instead. With a `dim`, it reduces along that dimension or dimension list.

```text
flowtensor:var(dim: number | {number}?, keepdim: boolean?, unbiased: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_var", {})
local t = F:new({ 1, 2, 3, 4 })
print(string.format("%.4f", t:var():to_table()[1])) -- 1.2500
print(string.format("%.4f", t:var(nil, nil, true):to_table()[1])) -- 1.6667
```

:::warning[Gotcha]

- The default is population variance (divide by `n`). `unbiased` must be exactly `true` to switch to `n - 1`.

:::

:::note[Note]

- It reads numbers through `elementToNumber`.

:::

### std(dim?, keepdim?, unbiased?)

**Use case:** Measure spread as the square root of the variance.

`std` is native. It calls `var` with the same arguments and takes the square root with the `sqrt` operation. `unbiased` defaults to `false` (population form).

```text
flowtensor:std(dim: number | {number}?, keepdim: boolean?, unbiased: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_std", {})
local t = F:new({ 1, 2, 3, 4 })
print(string.format("%.4f", t:std():to_table()[1])) -- 1.1180
```

:::warning[Gotcha]

- `std` follows the same default as `var`: population, not sample. Pass `true` as the third argument for the sample form.

:::

### norm()

**Use case:** Measure the overall size of the tensor as one number.

`norm` is native. It computes the square root of the sum of squared elements, using the element `mul`, `add`, and `sqrt` operations. The result has shape `{1}`.

```text
flowtensor:norm(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_norm", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(string.format("%.4f", t:norm():to_table()[1])) -- 5.4772
```

:::warning[Gotcha]

- It takes no `p`, `dim`, or `keepdim` arguments on Flow. To normalize with another norm order or dimension, use the numeric projection.

:::

### logsumexp(dim?, keepdim?)

**Use case:** Compute the log of the sum of exponentials in a stable way.

`logsumexp` is native. It subtracts the maximum, applies `exp`, sums, takes `log`, and adds the maximum back. The default `dim` is the last dimension, and the reduced dimension is removed unless `keepdim = true`.

```text
flowtensor:logsumexp(dim: number | {number}?, keepdim: boolean?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_lse", {})
local t = F:new({ 1, 2 })
print(string.format("%.4f", t:logsumexp():to_table()[1])) -- 2.3133
```

:::warning[Gotcha]

- Pass a single positive dimension number. The implementation squeezes that exact dimension when `keepdim` is not `true`, so a table of dimensions is not safe there.

:::

:::note[Note]

- It uses numeric `exp` and `log` through the number fallback.

:::

### softmax(dim?)

**Use case:** Turn values into probabilities that sum to `1` along one dimension.

`softmax` is native. It subtracts the maximum along `dim`, applies `exp`, and divides by the sum of the exponentials. The default dimension is the last dimension.

```text
flowtensor:softmax(dim: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_softmax", {})
local t = F:new({ 1, 2 })
local p = t:softmax()
print(string.format("%.4f", p:to_table()[2])) -- 0.7311
```

:::tip[Tip]

- Pass a single positive dimension number. The result keeps the same shape as the input.

:::

:::note[Note]

- It uses numeric `exp` through the number fallback.

:::

### cumsum(dim?)

**Use case:** Add values in order, keeping a running total at each position.

`cumsum` is native. It sums along `dim` from the first position to the last. When `dim` is omitted, it uses the last dimension. Negative dims count from the end.

```text
flowtensor:cumsum(dim: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_cumsum", {})
local t = F:new({ 1, 2, 3 })
print(table.concat(t:cumsum():to_table(), " ")) -- 1 3 6
```

:::warning[Gotcha]

- A bad dimension raises `FlowTensor.cumsum: bad dim`.

:::

:::note[Note]

- The gradient of a prefix sum is a reverse sum of the incoming gradient. This rule is native.

:::

### all()

**Use case:** Ask whether every element is true (not zero).

`all` is native. It turns each element into a truth value with `elementToNumber` (zero is false, anything else is true). It returns a one-element FlowTensor with `elementConstructor(1)` for true and `elementConstructor(0)` for false.

```text
flowtensor:all(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_all", {})
local t = F:new({ 1, 2 })
print(t:all():to_table()[1]) -- 1
```

:::warning[Gotchas]

- Calling it on a tensor with `requires_grad = true` raises `FlowTensor.all: a boolean reduction has no gradient`.
- The result is a FlowTensor, not a plain boolean. Compare with `1` or use `elementToNumber`.
- It takes no `dim` argument on Flow. It reduces every element.

:::

### any()

**Use case:** Ask whether at least one element is true (not zero).

`any` is native. It returns a one-element FlowTensor with `elementConstructor(1)` when at least one element is not zero, or `elementConstructor(0)` otherwise.

```text
flowtensor:any(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_any", {})
local t = F:new({ 0, 2 })
print(t:any():to_table()[1]) -- 1
```

:::warning[Gotchas]

- Calling it on a tensor with `requires_grad = true` raises `FlowTensor.any: a boolean reduction has no gradient`.
- It takes no `dim` argument on Flow. It reduces every element.

:::

### sum_expr(dim?, fn)

**Use case:** Add up a custom expression of each element.

`sum_expr` is delegated to the numeric projection. Flow calls `fn(ctx)` for each element and adds the returned numbers. The context fields match the normal Tensor method (`index`, `indices`, `value`, `currentSum`, `tensor`). `ctx.value` is a plain number from the projection.

```text
flowtensor:sum_expr(dim: Indices?, fn: (ctx: SumContext) -> number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_sumexpr", {})
local t = F:new({ 1, 2, 3 })
local out = t:sum_expr(nil, function(ctx)
    return ctx.value * ctx.value
end)
print(out:to_table()[1]) -- 14
```

:::warning[Gotchas]

- The callback receives numbers, not your element tables.
- Gradients come from the numeric replay and use finite differences, because the callback is opaque Lua code.

:::

### trace()

**Use case:** Sum the main diagonal of a matrix.

`trace` is delegated. For a square or rectangular matrix it sums the elements where row equals column. The result is a FlowTensor.

```text
flowtensor:trace(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_trace", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:trace():to_table()[1]) -- 5
```

:::note[Note]

- It uses the numeric projection, so a custom element type is read with `elementToNumber`.

:::

### frobenius()

**Use case:** Measure the size of a matrix as the square root of the sum of squares.

`frobenius` is delegated. It returns a one-element FlowTensor, the Frobenius norm of all elements.

```text
flowtensor:frobenius(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_frobenius", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(string.format("%.4f", t:frobenius():to_table()[1])) -- 5.4772
```

:::tip[Tip]

- It runs on projected numbers. Use `norm` for the native square-root version.

:::

### where(condition, y)

**Use case:** Choose each element from this tensor or from `y`, based on a mask.

`where` is native. It keeps `self` where the mask element is not zero, and uses `y` elsewhere. The mask can be a same-flow FlowTensor or a normal tensor and must have the same number of elements. `y` can be a number, a same-flow FlowTensor, a normal tensor, or a constant value.

```text
flowtensor:where(condition: FlowTensor<T> | Tensor, y: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_where", {})
local t = F:new({ 1, 2, 3, 4 })
local mask = F:new({ 1, 0, 1, 0 })
print(table.concat(t:where(mask, 0):to_table(), " ")) -- 1 0 3 0
```

:::warning[Gotchas]

- A mask with a different size raises `FlowTensor.where: mask numel mismatch`.
- A bad mask type raises `FlowTensor: mask must be a FlowTensor or a Tensor`. A FlowTensor mask from another flow raises `FlowTensor: mask flow mismatch`.

:::

:::note[Note]

- The backward pass sends the gradient to `self` where the mask is true and to `y` where it is false.

:::

### masked_fill(mask, value)

**Use case:** Replace elements with a value at positions chosen by a mask.

`masked_fill` is native. Where the mask element is not zero, it fills the cell with `value` (a number is built with `elementConstructor`; a table is copied). Elsewhere it keeps the source element. The mask must have the same number of elements as `self`.

```text
flowtensor:masked_fill(mask: FlowTensor<T> | Tensor, value: number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_maskedfill", {})
local t = F:new({ 1, 2, 3, 4 })
local mask = F:new({ 1, 0, 1, 0 })
print(table.concat(t:masked_fill(mask, 9):to_table(), " ")) -- 9 2 9 4
```

:::warning[Gotcha]

- A mask with a different size raises `FlowTensor.masked_fill: mask numel mismatch`.

:::

:::note[Note]

- The gradient is zero at filled cells. Other cells pass the gradient through.

:::

### masked_select(mask)

**Use case:** Keep only the elements where a mask is true, as a flat list.

`masked_select` is native. It returns a 1-D FlowTensor with the elements whose mask entry is not zero, in row-major order. The mask can be a same-flow FlowTensor or a normal tensor and must have the same number of elements.

```text
flowtensor:masked_select(mask: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_maskedselect", {})
local t = F:new({ 1, 2, 3, 4 })
local mask = F:new({ 1, 0, 1, 0 })
local out = t:masked_select(mask)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 1 3
```

:::warning[Gotcha]

- A mask with a different size raises `FlowTensor.masked_select: mask numel mismatch`.

:::

:::note[Note]

- The result is always 1-D, even when the source has a higher rank.

:::

### index_select(dim, index)

**Use case:** Pick whole slices along one dimension by a list of positions.

`index_select` is native. `index` is a FlowTensor or normal tensor of 1-based position numbers, read with `elementToNumber`. It returns a tensor with the same shape except that `dim` takes the length of `index`. Negative dims count from the end.

```text
flowtensor:index_select(dim: number, index: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_indexselect", {})
local t = F:new({ { 10, 20 }, { 30, 40 }, { 50, 60 } })
local index = F:new({ 3, 1 }, { 2 })
local out = t:index_select(1, index)
print(table.concat(out:to_table(), " ")) -- 50 60 10 20
```

:::warning[Gotchas]

- A bad index type raises `FlowTensor.index_select: index must be a FlowTensor or a Tensor`.
- A bad dimension raises `FlowTensor.index_select: bad dim`. An index outside the dimension raises `FlowTensor.index_select: index out of range`.
- Use whole-number index elements. The check tests the range but does not test for a fraction.

:::

:::note[Note]

- Repeated indices are allowed. The backward pass adds the gradients at repeated positions.

:::

### gather(dim, index)

**Use case:** Read elements at positions that can differ in every output cell.

`gather` is delegated to the numeric projection. For each output position, it reads from `self` at the position given by `index` along `dim`, with 1-based indices. `index` must be an integer tensor (for example `Int64`) or a FlowTensor with whole-number values. The output shape matches `index`.

```text
flowtensor:gather(dim: number, index: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_gather", {})
local t = F:new({ { 10, 20, 30 }, { 40, 50, 60 } })
local index = LewaTorch.tensor({ { 1, 3 }, { 2, 1 } }, nil, nil, LewaTorch.Enums.DType.Int64)
local out = t:gather(2, index)
print(table.concat(out:to_table(), " ")) -- 10 30 50 40
```

:::warning[Gotchas]

- The index tensor must have the same rank as the source and 1-based values along `dim`.
- Gradients use the numeric replay and finite differences.

:::

### eq(other)

**Use case:** Compare each element with another value for equality.

`eq` is delegated. It compares projected numbers and returns a FlowTensor whose elements are `1` where equal and `0` otherwise. `other` can be a number, a normal tensor, or a same-flow FlowTensor.

```text
flowtensor:eq(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_eq", {})
local a = F:new({ 1, 2, 3 })
local b = F:new({ 2, 2, 2 })
print(table.concat(a:eq(b):to_table(), " ")) -- 0 1 0
```

:::warning[Gotcha]

- `==` on two FlowTensors checks object identity, not values. Use `eq` or `allclose` for values.

:::

:::note[Note]

- The comparison runs on projected numbers.

:::

### ne(other)

**Use case:** Compare each element with another value for inequality.

`ne` is delegated. It returns `1` where the projected values differ and `0` where they are equal.

```text
flowtensor:ne(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_ne", {})
local a = F:new({ 1, 2, 3 })
local b = F:new({ 2, 2, 2 })
print(table.concat(a:ne(b):to_table(), " ")) -- 1 0 1
```

:::note[Note]

- The comparison runs on projected numbers.

:::

### lt(other)

**Use case:** Check which elements are less than another value.

`lt` is delegated. It returns `1` where `self` is less than `other` and `0` otherwise.

```text
flowtensor:lt(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_lt", {})
local a = F:new({ 1, 2, 3 })
local b = F:new({ 2, 2, 2 })
print(table.concat(a:lt(b):to_table(), " ")) -- 1 0 0
```

:::warning[Gotcha]

- The `<` operator is not defined for FlowTensors. Use `lt`.

:::

### le(other)

**Use case:** Check which elements are less than or equal to another value.

`le` is delegated. It returns `1` where `self` is less than or equal to `other` and `0` otherwise.

```text
flowtensor:le(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_le", {})
local a = F:new({ 1, 2, 3 })
local b = F:new({ 2, 2, 2 })
print(table.concat(a:le(b):to_table(), " ")) -- 1 1 0
```

:::note[Note]

- Values are compared on the numeric projection.

:::

### gt(other)

**Use case:** Check which elements are greater than another value.

`gt` is delegated. It returns `1` where `self` is greater than `other` and `0` otherwise.

```text
flowtensor:gt(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_gt", {})
local a = F:new({ 1, 2, 3 })
local b = F:new({ 2, 2, 2 })
print(table.concat(a:gt(b):to_table(), " ")) -- 0 0 1
```

:::note[Note]

- Values are compared on the numeric projection.

:::

### ge(other)

**Use case:** Check which elements are greater than or equal to another value.

`ge` is delegated. It returns `1` where `self` is greater than or equal to `other` and `0` otherwise.

```text
flowtensor:ge(other: FlowTensor<T> | Tensor | number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_ge", {})
local a = F:new({ 1, 2, 3 })
local b = F:new({ 2, 2, 2 })
print(table.concat(a:ge(b):to_table(), " ")) -- 0 1 1
```

:::note[Note]

- Values are compared on the numeric projection.

:::

### isclose(other, rtol?, atol?)

**Use case:** Compare elements with a tolerance for small rounding differences.

`isclose` is delegated. It returns a FlowTensor of `1` and `0` values. Two values count as close when their difference is at most `atol + rtol * abs(other)`. `rtol` defaults to `1e-5` and `atol` defaults to `1e-8`.

```text
flowtensor:isclose(other: FlowTensor<T> | Tensor, rtol: number?, atol: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_isclose", {})
local a = F:new({ 1, 2 })
local b = F:new({ 1, 2 })
print(table.concat(a:isclose(b):to_table(), " ")) -- 1 1
```

:::tip[Tips]

- The tolerances are optional. Pass them when comparing values that were rounded.
- The result is a FlowTensor of numbers; to get one boolean, use `allclose`.

:::

### allclose(other, rtol?, atol?)

**Use case:** Ask whether two tensors have close values in every position.

`allclose` is delegated. It returns one plain boolean: `true` when every pair of projected values is close under `atol + rtol * abs(other)`, and `false` otherwise. `rtol` defaults to `1e-5` and `atol` defaults to `1e-8`.

```text
flowtensor:allclose(other: FlowTensor<T> | Tensor, rtol: number?, atol: number?): boolean
```

```lua
local F = Flow.New("ex_allclose", {})
local a = F:new({ 1, 2 })
local b = F:new({ 1, 2 })
print(a:allclose(b)) -- true
```

:::warning[Gotcha]

- Shapes must match, and every paired value must be close.

:::

:::note[Note]

- The result is a boolean, not a FlowTensor.

:::

### isnan()

**Use case:** Find elements that are NaN (not a number).

`isnan` is delegated. It returns `1` where the projected element is NaN and `0` otherwise.

```text
flowtensor:isnan(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_isnan", {})
local t = F:new({ 1, 0 / 0 })
print(table.concat(t:isnan():to_table(), " ")) -- 0 1
```

:::tip[Tip]

- For a custom element type, define `elementToNumber` so a missing value can map to `0 / 0`.

:::

### isinf()

**Use case:** Find elements that are positive or negative infinity.

`isinf` is delegated. It returns `1` where the projected element is infinite and `0` otherwise.

```text
flowtensor:isinf(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_isinf", {})
local t = F:new({ 1, math.huge })
print(table.concat(t:isinf():to_table(), " ")) -- 0 1
```

:::note[Note]

- Both `math.huge` and `-math.huge` count as infinity.

:::

### isfinite()

**Use case:** Find elements that are neither NaN nor infinite.

`isfinite` is delegated. It returns `1` where the projected element is a normal number and `0` otherwise.

```text
flowtensor:isfinite(): FlowTensor<T>
```

```lua
local F = Flow.New("ex_isfinite", {})
local t = F:new({ 1, math.huge })
print(table.concat(t:isfinite():to_table(), " ")) -- 1 0
```

:::note[Note]

- NaN and both infinities are not finite.

:::

## Linear algebra methods

Matrix methods work in the usual way: a matrix is a 2-D tensor, rows first. `matmul` and `dot` are native and keep gradients exact for your element type. The other methods in this section are delegated to the numeric projection.

### matmul(other)

**Use case:** Multiply two 2-D matrices.

`matmul` is native. Both operands must be 2-D and the number of columns in `self` must equal the number of rows in `other`. Elements combine with your `mul` and `add` operations, so the product stays in your element type. `other` can be a same-flow FlowTensor or a normal tensor. A number operand is rejected.

```text
flowtensor:matmul(other: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_matmul", {})
local a = F:new({ { 1, 2 }, { 3, 4 } })
local b = F:new({ { 5, 6 }, { 7, 8 } })
local out = a:matmul(b)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 19 22 43 50
```

:::warning[Gotchas]

- A number operand raises `FlowTensor.matmul needs a tensor operand`. Another type raises `FlowTensor.matmul needs a tensor operand, got <type>`.
- A rank that is not 2 raises `FlowTensor matmul needs 2D input` or `FlowTensor matmul needs 2D operand`.
- A size mismatch raises `FlowTensor matmul inner dimension mismatch`.
- A FlowTensor from another flow raises `FlowTensor: flow mismatch`.
- Higher-rank batches are not supported by the Flow version. Use `bmm` for batched products through the projection.

:::

### dot(other)

**Use case:** Multiply two tensors element by element and add all results.

`dot` is native. It multiplies the two tensors with `mul` (with broadcasting) and sums every element with `sum`. The result has shape `{1}`. It is not limited to 1-D vectors.

```text
flowtensor:dot(other: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_dot", {})
local a = F:new({ 1, 2, 3 })
local b = F:new({ 4, 5, 6 })
print(table.concat(a:dot(b):to_table(), " ")) -- 32
```

:::tip[Tip]

- The result is a one-element FlowTensor, not a plain number. Read it with `:item()` or `:to_table()`.

:::

:::warning[Gotcha]

- The operands must broadcast like normal tensor math.

:::

### mv(vec)

**Use case:** Multiply a matrix by a vector.

`mv` is delegated. It takes a 2-D matrix and a 1-D vector and returns a 1-D FlowTensor. The matrix columns must equal the vector length.

```text
flowtensor:mv(vec: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_mv", {})
local matrix = F:new({ { 1, 2 }, { 3, 4 } })
local vector = F:new({ 5, 6 })
local out = matrix:mv(vector)
print(table.concat(out.shape, " ")) -- 2
print(table.concat(out:to_table(), " ")) -- 17 39
```

:::tip[Tip]

- It runs through the numeric projection. Use `matmul` with a reshaped second operand when you need element-aware products.

:::

### outer(other)

**Use case:** Multiply a vector by another vector to make a matrix of all pairs.

`outer` is delegated. Each output cell `(i, j)` is `self[i] * other[j]`. Two 1-D vectors of lengths `n` and `m` give shape `{n, m}`.

```text
flowtensor:outer(other: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_outer", {})
local a = F:new({ 1, 2 })
local b = F:new({ 3, 4 })
local out = a:outer(b)
print(table.concat(out.shape, " ")) -- 2 2
print(table.concat(out:to_table(), " ")) -- 3 4 6 8
```

:::warning[Gotchas]

- Both inputs must be 1-D.
- The result runs on projected numbers and uses finite-difference gradients.

:::

### bmm(other)

**Use case:** Multiply two batches of matrices.

`bmm` is delegated. `self` has shape `{B, N, K}` and `other` has shape `{B, K, M}`. The result has shape `{B, N, M}` for each batch item.

```text
flowtensor:bmm(other: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_bmm", {})
local a = F:new({ {{1, 2}}, {{3, 4}} }, { 2, 1, 2 })
local b = F:new({ {{1}, {1}}, {{1}, {1}} }, { 2, 2, 1 })
local out = a:bmm(b)
print(table.concat(out.shape, " ")) -- 2 1 1
```

:::tip[Tip]

- It runs on the numeric projection, so use `matmul` in a loop when you need element-aware products.

:::

:::warning[Gotcha]

- The batch sizes must match. Both inputs must be 3-D.

:::

### addmm(mat1, mat2, alpha?, beta?)

**Use case:** Add a scaled matrix product to this tensor in one call.

`addmm` is delegated. It computes `beta * self + alpha * (mat1 @ mat2)`. `alpha` and `beta` default to `1`.

```text
flowtensor:addmm(mat1: FlowTensor<T> | Tensor, mat2: FlowTensor<T> | Tensor, alpha: number?, beta: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_addmm", {})
local bias = F:new({ { 0, 0 }, { 0, 0 } })
local a = F:new({ { 1, 2 }, { 3, 4 } })
local b = F:new({ { 1, 0 }, { 0, 1 } })
local out = bias:addmm(a, b, 1, 1)
print(table.concat(out:to_table(), " ")) -- 1 2 3 4
```

:::warning[Gotcha]

- The shapes follow the normal Tensor rules: `self` must broadcast to the result shape of the product.

:::

:::note[Note]

- The result is computed on the numeric projection.

:::

### hadamard(other)

**Use case:** Multiply two tensors element by element with the same shapes.

`hadamard` is delegated. It multiplies matching projected values. Unlike `mul`, it does not broadcast.

```text
flowtensor:hadamard(other: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_hadamard", {})
local a = F:new({ { 1, 2 }, { 3, 4 } })
local b = F:new({ { 10, 20 }, { 30, 40 } })
print(table.concat(a:hadamard(b):to_table(), " ")) -- 10 40 90 160
```

:::tip[Tip]

- `mul` does the same math on FlowTensors and also broadcasts. Prefer `mul` for elementwise products.

:::

:::warning[Gotcha]

- The inputs must have identical shapes.

:::

### kron(other)

**Use case:** Build the Kronecker product of two matrices.

`kron` is delegated. Each element of `self` scales a whole copy of `other`. The output shape is the product of row counts by the product of column counts.

```text
flowtensor:kron(other: FlowTensor<T> | Tensor): FlowTensor<T>
```

```lua
local F = Flow.New("ex_kron", {})
local a = F:new({ { 1, 2 } })
local b = F:new({ { 3, 4 } })
print(table.concat(a:kron(b):to_table(), " ")) -- 3 4 6 8
```

:::warning[Gotcha]

- Both inputs must be 2-D FlowTensors of the same flow.

:::

### diag(offset?)

**Use case:** Build a diagonal matrix from a vector, or read a diagonal from a matrix.

`diag` is delegated. On a 1-D tensor it returns a 2-D matrix with those values on the diagonal. On a 2-D tensor it returns the diagonal as a 1-D tensor. `offset` shifts the diagonal; it defaults to `0`.

```text
flowtensor:diag(offset: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_diag", {})
local v = F:new({ 1, 2 })
local m = v:diag()
print(table.concat(m.shape, " ")) -- 2 2
print(table.concat(m:to_table(), " ")) -- 1 0 0 2
```

:::note[Note]

- The result runs on the numeric projection.

:::

### triu(k?)

**Use case:** Keep the upper triangle of a matrix and set the rest to zero.

`triu` is delegated. It keeps entries where the column index minus the row index is at least `k`. `k` defaults to `0` (the main diagonal). Entries below the kept part become zero.

```text
flowtensor:triu(k: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_triu", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(table.concat(t:triu():to_table(), " ")) -- 1 2 0 4
```

:::tip[Tip]

- It runs on the numeric projection. Use a positive `k` to move the cutoff above the main diagonal, or a negative `k` to move it below.

:::

### tril(k?)

**Use case:** Keep the lower triangle of a matrix and set the rest to zero.

`tril` is delegated. It keeps entries where the column index minus the row index is at most `k`. `k` defaults to `0` (the main diagonal).

```text
flowtensor:tril(k: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_tril", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(table.concat(t:tril():to_table(), " ")) -- 1 0 3 4
```

:::note[Note]

- It runs on the numeric projection.

:::

### cross(other, dim?)

**Use case:** Compute the cross product of two 3-D vectors.

`cross` is delegated. Both inputs have length `3` along `dim`, which defaults to the last dimension. The result is a FlowTensor of the same shape.

```text
flowtensor:cross(other: FlowTensor<T> | Tensor, dim: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_cross", {})
local a = F:new({ 1, 0, 0 })
local b = F:new({ 0, 1, 0 })
print(table.concat(a:cross(b):to_table(), " ")) -- 0 0 1
```

:::warning[Gotcha]

- For a custom element type, `cross` runs on the projected numbers, not on your element operations.

:::

### cdist(other, p_norm?)

**Use case:** Compute the distance from each row of this matrix to each row of another.

`cdist` is delegated. For two 2-D tensors with `n` and `m` rows, it returns shape `{n, m}` of pairwise row distances. `p_norm` defaults to `2` (straight-line distance).

```text
flowtensor:cdist(other: FlowTensor<T> | Tensor, p_norm: number?): FlowTensor<T>
```

```lua
local F = Flow.New("ex_cdist", {})
local a = F:new({ { 1, 0 }, { 0, 1 } })
local b = F:new({ { 4, 0 }, { 0, 5 } })
local out = a:cdist(b)
print(table.concat(out.shape, " ")) -- 2 2
print(out:to_table()[1]) -- 3
```

:::warning[Gotcha]

- It runs on the numeric projection. `pdist` is not declared on FlowTensor; use `cdist` or the projection.

:::

## Mapping and conversion methods

These methods transform values with a Lua callback or report storage sizes.

### map(fn)

**Use case:** Apply a Lua function to every element and get a new FlowTensor.

`map` is delegated. Flow runs the normal Tensor method on the numeric projection. `fn` receives a plain number and returns a plain number. The results are wrapped back as elements with `elementConstructor`.

```text
flowtensor:map(fn: (number) -> number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_map", {})
local t = F:new({ 1, 2, 3 })
local out = t:map(function(v) return v * 2 end)
print(table.concat(out:to_table(), " ")) -- 2 4 6
```

:::warning[Gotchas]

- The callback sees numbers, not elements. For a table element type, it works on the numbers from `elementToNumber`.
- Gradients for `map` use finite differences. Prefer named operations when you train.

:::

### map2(other, fn)

**Use case:** Combine two tensors element by element with a Lua function.

`map2` is delegated. `fn` receives the projected number from `self` and the projected number from `other`, and returns a number. The inputs must have the same shape or the same number of elements.

```text
flowtensor:map2(other: FlowTensor<T> | Tensor, fn: (number, number) -> number): FlowTensor<T>
```

```lua
local F = Flow.New("ex_map2", {})
local a = F:new({ 1, 2 })
local b = F:new({ 10, 20 })
local out = a:map2(b, function(x, y) return x + y end)
print(table.concat(out:to_table(), " ")) -- 11 22
```

:::warning[Gotchas]

- `map2` does not broadcast like `add`. Match shapes or use `add`.
- The callback receives numbers, not elements.

:::

### to_buffer()

**Use case:** Get the tensor values as raw bytes.

`to_buffer` is delegated. It returns the bytes of the Float32 numeric projection, in row-major order. The buffer has `4 * numel` bytes.

```text
flowtensor:to_buffer(): buffer
```

```lua
local F = Flow.New("ex_tobuffer", {})
local t = F:new({ 1, 2, 3, 4 })
print(buffer.len(t:to_buffer())) -- 16
```

:::warning[Gotcha]

- The bytes are Float32 numbers from the projection. Your custom element type is not encoded.

:::

:::note[Note]

- The buffer is not a FlowTensor. Use the normal buffer library to read it.

:::

### toString(precision?)

**Use case:** Format the tensor values as a string.

`toString` is delegated. It returns the normal Tensor string form of the numeric projection. The optional `precision` limits how many digits are shown.

```text
flowtensor:toString(precision: number?): string
```

```lua
local F = Flow.New("ex_tostring2", {})
local t = F:new({ 1, 2 })
print(type(t:toString(2))) -- string
```

:::note[Note]

- `tostring(t)` and `t:toString()` use the same projection printer.

:::

### nbytes()

**Use case:** Read the size of the numeric projection in bytes.

`nbytes` is delegated to the Tensor projection. For a Float32 projection, the value is `4 * numel`.

```text
flowtensor:nbytes(): number
```

```lua
local F = Flow.New("ex_nbytes", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:nbytes()) -- 16
```

:::warning[Gotcha]

- This is the size of the Float32 projection, not a count of your element tables.

:::

:::note[Note]

- The aliases `byteCount`, `getByteCount`, and `byteSize` return the same value.

:::

### logical_bytes()

**Use case:** Read the logical size of the tensor in bytes.

`logical_bytes` is delegated. It returns `numel` times the element size of the projection, which is `4 * numel` for Float32.

```text
flowtensor:logical_bytes(): number
```

```lua
local F = Flow.New("ex_logicalbytes", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:logical_bytes()) -- 16
```

:::note[Note]

- It uses the element size of the numeric projection (4 bytes).

:::

### byteCount()

**Use case:** Read the total byte size of the numeric projection.

`byteCount` is delegated. It returns the storage byte count of the Float32 projection, which is `4 * numel`.

```text
flowtensor:byteCount(): number
```

```lua
local F = Flow.New("ex_bytecount", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:byteCount()) -- 16
```

:::note[Note]

- It is an alias-like size method. `nbytes` returns the same number.

:::

### getByteCount()

**Use case:** Read the total byte size of the numeric projection.

`getByteCount` is delegated. It returns the same storage byte count as `nbytes`.

```text
flowtensor:getByteCount(): number
```

```lua
local F = Flow.New("ex_getbytecount", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:getByteCount()) -- 16
```

:::note[Note]

- It returns a plain number and works on the Float32 projection.

:::

### byteSize()

**Use case:** Read the total byte size of the numeric projection.

`byteSize` is delegated. It returns the same storage byte count as `nbytes`.

```text
flowtensor:byteSize(): number
```

```lua
local F = Flow.New("ex_bytesize", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:byteSize()) -- 16
```

:::note[Note]

- It returns a plain number.

:::

### elementSize()

**Use case:** Read the byte size of one projected element.

`elementSize` is delegated. It returns the element size of the Float32 projection, which is `4` bytes.

```text
flowtensor:elementSize(): number
```

```lua
local F = Flow.New("ex_elementsize", {})
local t = F:new({ { 1, 2 }, { 3, 4 } })
print(t:elementSize()) -- 4
```

:::warning[Gotcha]

- The element size describes the projection, not your custom element tables.

:::

## Combine the methods

These examples mix several Flow features. They are the place to see how the pieces fit together.

### Recipe: complex numbers

Register a complex number flow with tables `{ re, im }`, then multiply two tensors of complex values.

```lua
local function cx(re, im) return { re = re, im = im } end

local Complex = Flow.New("recipe_complex", {
    elementConstructor = function(n) return cx(n, 0) end,
    elementToNumber = function(z) return math.sqrt(z.re * z.re + z.im * z.im) end,
    zero = cx(0, 0),
    one = cx(1, 0),
    operations = {
        add = function(a, b) return cx(a.re + b.re, a.im + b.im) end,
        sub = function(a, b) return cx(a.re - b.re, a.im - b.im) end,
        mul = function(a, b)
            return cx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
        end,
        div = function(a, b)
            local d = b.re * b.re + b.im * b.im
            return cx((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d)
        end,
        neg = function(a) return cx(-a.re, -a.im) end,
    },
})

local z = Complex:wrap({ cx(1, 2), cx(3, -1) }, { 2 })
local w = Complex:wrap({ cx(0, 1), cx(2, 0) }, { 2 })
local p = z:mul(w)
print(p:get({ 1 }).re, p:get({ 1 }).im) -- -2 1
```

### Recipe: max-plus algebra

In max-plus algebra, "add" is `max` and "multiply" is `+`. Set `zero` and `one` to the correct identities.

```lua
local MaxPlus = Flow.New("recipe_maxplus", {
    zero = -math.huge,
    one = 0,
    operations = {
        add = function(a, b) return math.max(a, b) end,
        mul = function(a, b) return a + b end,
    },
})

local a = MaxPlus:new({ { 1, 3 }, { 2, 0 } })
local b = MaxPlus:new({ { 2, 1 }, { -1, 5 } })
local c = a:mul(b)
print(table.concat(c:to_table(), " ")) -- 3 4 1 5
```

### Recipe: one manual training step

Flow builds a graph, runs `backward`, and then you update the element array by hand. Here the loss is `w * w`, so the gradient at `w = 2` is `4`.

```lua
local F = Flow.New("recipe_train", {})
local w = F:new({ 2 }, { 1 }, true)
local loss = w:mul(w):sum()
loss:backward()
w.elements[1] -= 0.1 * w.grad.elements[1]
print(string.format("%.2f", w:to_table()[1])) -- 1.60
```

### Recipe: a non-differentiable storage flow

A quantized flow sets `differentiable = false`. Use it for storage and inference, not training.

```lua
local SCALE = 127
local Q8 = Flow.New("recipe_q8", {
    elementConstructor = function(n) return math.floor(n * SCALE + 0.5) end,
    elementToNumber = function(q) return q / SCALE end,
    differentiable = false,
})
local q = Q8:new({ { 0.5, 1 } })
print(q.requires_grad) -- false
```

### Recipe: move between Flow and normal tensors

Use `to_tensor` to reach normal Tensor code and `Flow:tensor` to wrap numbers back as a constant FlowTensor.

```lua
local F = Flow.New("recipe_bridge", {})
local t = F:new({ 1, 2 })
local raw = t:to_tensor()
print(raw.dtype) -- LewaTorch.DType.Float32
local back = F:tensor(raw)
print(table.concat(back:to_table(), " ")) -- 1 2
```

## Checklist for a new element type

1. Write `elementConstructor` and `elementToNumber`. A non-number element type needs both.
2. Set `zero` and `one` when `0` and `1` are not the identities of your element math.
3. Define `operations` for every element operation you plan to call. Start with `add`, `sub`, `mul`, and `div`.
4. Decide `differentiable`. Set it to `false` for rounding, lookup tables, or comparisons.
5. Add `autograd` rules for the operations you train. Without a rule, Flow uses slow finite differences.
6. Set `metamethodAttempt = true` only when your elements have native operators with the meaning you want.
7. Test with `F:wrap` on a few hand-built elements before you trust `F:new`.
8. Call `Flow.Destroy(name)` when a test no longer needs the flow.

## Limits

- `matmul` is 2-D only. It needs both operands to be 2-D and the inner sizes to match.
- `sum` and `mean` with no `dim` return shape `{1}`.
- `argmax` and `argmin` need exactly one `dim`.
- `all` and `any` reduce every element and return shape `{1}`. They raise on a tensor that requires grad.
- `var` and `std` use population variance by default. Pass `unbiased = true` for the sample form.
- The numeric projection is always Float32, so delegated methods and printing round to Float32 precision.
- Delegated methods and custom operations without an `autograd` rule use finite-difference gradients. They are slow for training.
- The registry is global to the server. Names stay until you call `Flow.Destroy`.
- In-place math (`add_`, `sub_`, `mul_`, `div_`) requires a leaf tensor that does not require grad. `set_`, `fill_`, `zero_`, and `copy_` do not check this, so use them on buffers only.
- `backward` replaces `.grad` on nodes in the current graph and keeps older `.grad` on nodes outside it.
- `==` on two FlowTensors checks the same object, not equal values. Use `allclose` or compare `to_table` results.
- A `FlowTensor` from one flow cannot mix with a FlowTensor from another flow in one operation.

## Error messages

| Message | Cause |
| --- | --- |
| `Flow.New needs a name` | The name is empty or not a string. |
| `Flow.New needs a config table` | The config is missing or not a table. |
| `Flow exists: <name> (call Flow.Destroy first)` | The name is already registered. |
| `Flow: shape must be a table of non-negative integers, got <type>` | A constructor shape is not a table. |
| `Flow: shape entry <i> must be a non-negative integer, got <value>` | A shape entry is negative, fractional, NaN, or infinite. |
| `Flow: config.elementToNumber is required for non-numeric elements` | The number fallback or projection reached a non-number element with no `elementToNumber`. |
| `Flow has no operation '<op>'; define config.operations.<op>` | An operation with no fallback was used on elements. |
| `Flow: operation '<op>' is not defined` | `:op` used a name missing from `config.operations`. |
| `Flow:new needs a non-empty array` | `F:new({})` or an empty nested table. |
| `Flow:new: ragged nested table (...) ` | Nested rows have different lengths. |
| `Flow:new: data has <n> values, shape <a x b> needs <m>` | Flat data count does not match the given shape. |
| `Flow:new shape rank mismatch` | A shape was given for a tensor input with a different rank. |
| `Flow:new shape mismatch` | A shape was given for a tensor input with a different dimension size. |
| `Flow:new: FlowTensor belongs to a different flow` | `F:new(otherFlowTensor)`. |
| `Flow:tensor needs a LewaTorch.Tensor` | `F:tensor` was called with something other than a normal tensor. |
| `FlowTensor.wrap: element count must match shape numel` | The element list count differs from the shape cell count. |
| `FlowTensor.get needs one index per dimension` | Wrong number of coordinates. |
| `FlowTensor.get index out of range` | A coordinate is outside `1 .. size` or not a whole number. |
| `FlowTensor.item needs numel == 1` | `item` on a tensor with more than one element. |
| `FlowTensor.set_ needs one index per dimension` | Wrong number of coordinates. |
| `FlowTensor.set_ index out of range` | A coordinate is outside `1 .. size`. |
| `FlowTensor.copy_: numel mismatch` | The source count differs from `self`. |
| `FlowTensor.copy_ needs a tensor source, got <type>` | The source is not a FlowTensor or tensor. |
| `FlowTensor: dim must be a number or a list of numbers` | A bad `dim` type was passed to a reduction. |
| `FlowTensor: dim out of range` | A `dim` is outside `1 .. ndim`. |
| `FlowTensor: duplicate dim` | The same dimension appears twice in a list. |
| `FlowTensor.reshape: more than one -1` | Two wildcard entries. |
| `FlowTensor.reshape: dims must be positive or -1` | A shape entry is zero or negative other than `-1`. |
| `FlowTensor.reshape: cannot infer dim` | The wildcard cannot divide the count evenly. |
| `FlowTensor.reshape numel mismatch` | The new shape has a different number of cells. |
| `FlowTensor.transpose: bad dims` | Dimensions are out of range, equal, missing, or not numbers. |
| `FlowTensor.t needs a 2D tensor` | `t()` on a tensor whose rank is not 2. |
| `FlowTensor.permute: order length mismatch` | The order list does not have one entry per dimension. |
| `FlowTensor.permute: order must be a permutation of 1..ndim` | The order repeats, misses, or leaves the range of a dimension. |
| `FlowTensor.narrow: bad dim` | A `dim` is outside the range. |
| `FlowTensor.narrow: range out of bounds` | Start and length leave the dimension. |
| `FlowTensor.unsqueeze: bad dim` | The position is outside `1 .. ndim + 1`. |
| `FlowTensor.flatten: bad dims` | The start or end dimension is invalid or out of order. |
| `FlowTensor.max needs at least one element` | `max` on an empty tensor. |
| `FlowTensor.min needs at least one element` | `min` on an empty tensor. |
| `FlowTensor.argmax needs a dim` | `argmax()` with no dimension. |
| `FlowTensor.argmax takes one dim` | `argmax` with more than one dimension. |
| `FlowTensor.argmin needs a dim` | `argmin()` with no dimension. |
| `FlowTensor.argmin takes one dim` | `argmin` with more than one dimension. |
| `FlowTensor.cumsum: bad dim` | The dimension is out of range. |
| `FlowTensor.all: a boolean reduction has no gradient` | `all` on a tensor that requires grad. |
| `FlowTensor.any: a boolean reduction has no gradient` | `any` on a tensor that requires grad. |
| `FlowTensor.index_select: index must be a FlowTensor or a Tensor` | A bad index argument. |
| `FlowTensor.index_select: bad dim` | The dimension is out of range. |
| `FlowTensor.index_select: index out of range` | An index value is outside the selected dimension. |
| `FlowTensor.masked_select: mask numel mismatch` | The mask length does not equal `numel`. |
| `FlowTensor.masked_fill: mask numel mismatch` | The mask length does not equal `numel`. |
| `FlowTensor.where: mask numel mismatch` | The mask length does not equal `numel`. |
| `FlowTensor: mask flow mismatch` | A mask FlowTensor comes from another flow. |
| `FlowTensor: mask must be a FlowTensor or a Tensor` | A mask is neither type. |
| `FlowTensor: operand shapes are not broadcastable` | Shapes do not broadcast from the right. |
| `FlowTensor: flow mismatch (operands come from different Flow definitions)` | Two tensors from different flows meet in a binary operation. |
| `FlowTensor: flow mismatch` | In-place, copy, or select operands come from another flow. |
| `FlowTensor.pow needs a number exponent` | `pow` with a non-number exponent. |
| `FlowTensor.matmul needs a tensor operand` | `matmul` with a number. |
| `FlowTensor.matmul needs a tensor operand, got <type>` | `matmul` with a non-tensor value. |
| `FlowTensor matmul needs 2D input` | `self` is not 2-D. |
| `FlowTensor matmul needs 2D operand` | `other` is not 2-D. |
| `FlowTensor matmul inner dimension mismatch` | `self` columns do not equal `other` rows. |
| `<op>_: in-place is not allowed on a requires_grad tensor` | In-place math on a tensor that requires grad. |
| `<op>_: in-place is only allowed on a leaf tensor` | In-place math on an operation result. |
| `FlowTensor: in-place operand numel mismatch` | In-place operand count differs. |
| `FlowTensor: unsupported in-place operand <type>` | In-place operand is not a number, FlowTensor, or tensor. |
| `FlowTensor.<name> is not supported; operate on .tensor explicitly` | A denied method was called. |
| `FlowTensor has no method <name>` | A delegated name does not exist on Tensor. |

Some messages include values or details in parentheses. The table shows the fixed part of each message.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Flow exists: <name>` on a second run | The flow name is still in the global registry. | Call `Flow.Destroy(name)` before `Flow.New`, or use a unique name per example. |
| `elementToNumber is required` | A table element has no `elementToNumber`. | Add `elementToNumber = function(x) return x.value end` or your own reader. |
| `Flow:new` shape looks wrong for 3-D data | Nested-table inference is reliable for 1-D and 2-D only. | Pass the shape explicitly: `F:new(data, { 2, 2, 2 })`. |
| Gradient is `nil` after `backward` | The tensor was created without `requires_grad = true`, or the flow has `differentiable = false`. | Pass `true` as the third argument of `new`/`zeros`/`ones`/`full`, or use `requires_grad_(true)`. |
| Gradient is slow on a custom op | The op has no `autograd` rule, so Flow uses finite differences. | Add `autograd[name] = function(g, a, b) ... end`. |
| `in-place is not allowed` | In-place math was called on a graph tensor or a non-leaf. | Use the out-of-place form, or update `.elements` after `backward`. |
| `where` or `masked_fill` gives an error about the mask | The mask is a different type, another flow, or a different size. | Use a same-flow FlowTensor or normal tensor with the same number of elements. |
| `==` says two FlowTensors are not equal | `==` checks object identity, not values. | Use `a:allclose(b)` or compare `to_table()` results. |
| `print` or `to_table` fails on a custom flow | The flow has no `elementToNumber`. | Define `elementToNumber` in the config. |
| A 3-D `matmul` fails | Flow `matmul` accepts 2-D inputs only. | Use `bmm` or reshape to 2-D first. |

## Next steps

- [Tensors](./tensors.md): the normal numeric tensor, shapes, dtypes, and indexing.
- [Autograd](./autograd.md): gradients, graphs, and backward in depth.
- [Reference](./reference.md): the complete `FlowTensor` method list and `FlowConfig` fields.
- [Diagnostics and Extending](./tools.md): custom kernels, benchmarks, and testing helpers.
