--!strict
--////////////////////////////////////////////////////////////////////
-- Kernels.Custom  user kernels over plain numbers
--
-- LewaTorch.RegisterKernel{name, inputs, outputs?, dtype?, shape?, params?, forward, backward?}
-- registers a number-level kernel. forward and backward see number tables
-- indexed 0 .. numel-1, not tensors, spans, strides or dtypes. forward returns
-- one table per output (usually the ctx.output(i) tables); the call returns the
-- matching tensors as separate values. The wrapper allocates the outputs,
-- copies numbers in and out, records the autograd edge and rejects names that
-- collide with a built-in operation.
-- Set outputs = k (default 1) for k outputs: ctx.outputShapes lists their
-- shapes, ctx.start .. ctx.finish-1 covers the largest output, and forward must
-- return exactly k tables. backward runs once for each output that gets a
-- gradient and returns one table per forward input (usually the ctx.output(i)
-- tables): ctx.outputIndex names that output, ctx.input(nInputs+1) is its
-- gradient. Autograd adds the contributions from every output.
--
-- The public types live in Types: KernelSpec<O...> (the generic spec table),
-- KernelCallableOf<O...> (what Register returns), KernelForward,
-- KernelNumericContext (the ctx passed to forward and backward), KernelParams
-- and KernelNumberTable.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type DType = Types.DType
type Shape = Types.Shape
type KernelParams = Types.KernelParams
type KernelNumberTable = Types.KernelNumberTable
type KernelShapeSpec = Types.KernelShapeSpec
type KernelNumericContext = Types.KernelNumericContext
type KernelBackward = Types.KernelBackward
type KernelSpec<O...> = Types.KernelSpec<O...>
type KernelCallableOf<O...> = Types.KernelCallableOf<O...>
type KernelForward = Types.KernelForward
type ExecutionContext = Types.ExecutionContext
type KernelContext = Types.KernelContext
type OperationDefinition = Types.OperationDefinition
type OperationInputs = Types.OperationInputs
type KernelSignature = Types.KernelSignature
type Kernel = Types.Kernel
type BackwardFn = (Tensor, Tensor) -> {Tensor?}
local Enums = Types.Enums
local Registry = require(script.Parent.Registry)
local Store = require(script.Parent.Store)
local Operation = require(script.Parent.Parent.Execution.Operation)
local Context = require(script.Parent.Parent.Execution.Context)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
local Route = require(script.Parent.Parent.Core.Tensor.Op.Route)

local Custom = {}

type StoredSpec = {
    name: string,
    inputs: number,
    outputs: number,
    dtype: DType?,
    shape: KernelShapeSpec?,
    forward: KernelForward,
    backward: KernelBackward?,
    params: KernelParams,
}

local specs: {[string]: StoredSpec} = {}

local function resolveDType(v: DType | string | nil, label: string): DType?
    if v == nil then return nil end
    if type(v) == "string" then
        local d = DTypeDescriptor.FromName(v)
        -- Task 174fd: resolveDType -> register -> Register -> Lua caller (a closure, not pcall's C frame).
        if d == nil then error(label .. ": unknown dtype '" .. v .. "'", 4) end
        return d
    end
    if DTypeDescriptor.Exists(v) then return v end
    error(label .. ": dtype must be a dtype name or an Enums.DType value", 4)
end

-- Read a tensor's logical elements into a plain table keyed 0 .. numel-1.
-- Store.readFlat handles strides, dtypes and storage chunk boundaries.
local function readNumeric(t: Tensor): KernelNumberTable
    local n = t.numel
    local out: KernelNumberTable = {}
    if n == 0 then return out end
    local flat = Store.readFlat(t)
    for i = 0, n - 1 do out[i] = flat[i + 1] end
    return out
end

-- Write values[from .. from+count-1] into t's flat elements. A missing value
-- is a kernel bug (an element the loop never wrote), so it raises by name.
local function writeSlice(t: Tensor, values: KernelNumberTable, from: number, count: number, label: string)
    if count <= 0 then return end
    local src = table.create(count)
    for k = 0, count - 1 do
        local v = values[from + k]
        if v == nil then
            error(label .. ": did not write output index " .. tostring(from + k), 3)
        end
        src[k + 1] = v
    end
    Store.storeSlice(t, from, count, src)
end

local function inferShapes(spec: StoredSpec, inputs: {Tensor}): {{number}}
    local k = spec.outputs
    local s = spec.shape
    local out: {{number}} = {}
    if s == nil then
        for i = 1, k do out[i] = table.clone(inputs[1].shape) end
        return out
    end
    if type(s) == "function" then
        local shapes: {Shape} = {}
        for i = 1, spec.inputs do shapes[i] = table.clone(inputs[i].shape) end
        local r = s(shapes)
        if type(r) ~= "table" then
            error(spec.name .. ": shape function must return a shape table", 0)
        end
        local first = r[1]
        if k == 1 and type(first) ~= "table" then return { table.clone(r :: Shape) } end
        local list = r :: {Shape}
        if #list ~= k then
            error(spec.name .. ": shape function must return " .. k .. " shapes, got " .. #list, 0)
        end
        for i = 1, k do
            local one = list[i]
            if type(one) ~= "table" then
                error(spec.name .. ": shape " .. i .. " must be a table", 0)
            end
            out[i] = table.clone(one)
        end
        return out
    end
    local first = s[1]
    if k == 1 and type(first) ~= "table" then return { table.clone(s :: Shape) } end
    if type(first) == "table" then
        local list = s :: {Shape}
        if #list ~= k then
            error(spec.name .. ": shape list must have " .. k .. " entries", 0)
        end
        for i = 1, k do out[i] = table.clone(list[i]) end
        return out
    end
    local shared = s :: Shape
    for i = 1, k do out[i] = table.clone(shared) end
    return out
end

local function inferShape(spec: StoredSpec, inputs: {Tensor}): Shape
    return inferShapes(spec, inputs)[1]
end

function Custom.IsCustom(name: string): boolean
    return specs[name] ~= nil
end

-- Shared registration body. label names the public function in errors.
local function register<O...>(
    spec: KernelSpec<O...>,
    label: string
): KernelCallableOf<O...>
    -- Level 3 inside register (register -> Register -> caller).
    if type(spec) ~= "table" then
        error(label .. ": expected a spec table", 3)
    end
    local name = spec.name
    if type(name) ~= "string" or name == "" then
        error(label .. ": name must be a non-empty string", 3)
    end
    if Operation.Get(name) ~= nil and specs[name] == nil then
        error(label .. ": '" .. name .. "' is already a built-in operation", 3)
    end
    local nInputs = spec.inputs
    if type(nInputs) ~= "number" or nInputs < 1 or nInputs ~= math.floor(nInputs) then
        error(label .. " " .. name .. ": inputs must be a positive integer", 3)
    end
    local nOutputs: number = 1
    local rawOutputs = spec.outputs
    if rawOutputs ~= nil then
        if type(rawOutputs) ~= "number" or rawOutputs < 1 or rawOutputs ~= math.floor(rawOutputs) then
            error(label .. " " .. name .. ": outputs must be a positive integer", 3)
        end
        nOutputs = rawOutputs :: number
    end
    if type(spec.forward) ~= "function" then
        error(label .. " " .. name .. ": forward must be a function", 3)
    end
    local rawBackward = spec.backward
    local backwardFn: KernelBackward? = nil
    if rawBackward ~= nil then
        if type(rawBackward) ~= "function" then
            error(label .. " " .. name .. ": backward must be a function", 3)
        end
        backwardFn = rawBackward :: KernelBackward
    end
    local rawShape = spec.shape
    local shapeSpec: KernelShapeSpec? = nil
    if rawShape ~= nil then
        if type(rawShape) ~= "function" and type(rawShape) ~= "table" then
            error(label .. " " .. name .. ": shape must be a function or a shape table", 3)
        end
        shapeSpec = rawShape :: KernelShapeSpec
    end
    local rawParams = spec.params
    local paramsSpec: KernelParams = {}
    if rawParams ~= nil then
        if type(rawParams) ~= "table" then
            error(label .. " " .. name .. ": params must be a table", 3)
        end
        paramsSpec = rawParams :: KernelParams
    end
    local rawDtype = spec.dtype
    local dtypeInput: string | DType | nil = nil
    if rawDtype ~= nil then
        if type(rawDtype) == "string" then
            dtypeInput = rawDtype
        elseif type(rawDtype) == "table" or type(rawDtype) == "userdata" then
            dtypeInput = rawDtype :: DType
        else
            error(label .. " " .. name .. ": dtype must be a dtype name or an Enums.DType value", 3)
        end
    end
    local dtype = resolveDType(dtypeInput, label .. " " .. name)
    local forwardFn: KernelForward = spec.forward :: KernelForward

    local stored: StoredSpec = {
        name = name,
        inputs = nInputs,
        outputs = nOutputs,
        dtype = dtype,
        shape = shapeSpec,
        forward = forwardFn,
        backward = backwardFn,
        params = paramsSpec,
    }
    specs[name] = stored

    local definition: OperationDefinition = {
        name = name,
        differentiable = stored.backward ~= nil,
        fusible = false,
        validate = function(inputs: OperationInputs, _ctx: ExecutionContext)
            if #inputs ~= nInputs then
                error(name .. ": expected " .. nInputs .. " tensor input(s), got " .. #inputs, 0)
            end
            for i = 1, nInputs do
                local inp = inputs[i]
                if not Tensor.is_tensor(inp :: Tensor) then
                    error(name .. ": input " .. i .. " must be a tensor", 0)
                end
            end
        end,
        inferShape = function(inputs: OperationInputs) return inferShape(stored, inputs :: {Tensor}) end,
        inferShapes = function(inputs: OperationInputs) return inferShapes(stored, inputs :: {Tensor}) end,
        inferDType = function(inputs: OperationInputs)
            if dtype ~= nil then return dtype end
            return (inputs[1] :: Tensor).dtype
        end,
        inferDevice = function(inputs: OperationInputs)
            return (inputs[1] :: Tensor).device or Enums.Device.CPU
        end,
    }
    Operation.Register(definition)

    local function execute(_self: Kernel, kctx: KernelContext)
        local outShapes = inferShapes(stored, kctx.inputs)
        local outDType = if dtype ~= nil then dtype else kctx.inputs[1].dtype
        for i = 1, nOutputs do
            if kctx.outputs[i] == nil then
                kctx.outputs[i] = Tensor.new(outShapes[i], { dtype = outDType })
            end
        end
        local maxN = 0
        for i = 1, nOutputs do
            local n = kctx.outputs[i].numel
            if n > maxN then maxN = n end
        end
        local s, e = 0, maxN
        local partitioned = false
        local range = kctx.workRange
        if range ~= nil then
            s = range[1]; e = range[2]
            partitioned = true
        end
        local readers: {KernelNumberTable} = table.create(nInputs)
        local inShapes: {Shape} = table.create(nInputs)
        for i = 1, nInputs do
            readers[i] = readNumeric(kctx.inputs[i])
            inShapes[i] = table.clone(kctx.inputs[i].shape)
        end
        local outTables: {KernelNumberTable} = {}
        for i = 1, nOutputs do outTables[i] = {} end
        local ctxParams = kctx.execution.params
        local params: KernelParams = if ctxParams ~= nil then ctxParams else stored.params
        local out1 = kctx.outputs[1]
        local uctx: KernelNumericContext = {
            input = function(i: number): KernelNumberTable
                local r: KernelNumberTable? = readers[i]
                if r == nil then
                    error(name .. ": input " .. tostring(i) .. " does not exist (inputs = " .. nInputs .. ")", 2)
                end
                return r
            end,
            output = function(i: number): KernelNumberTable
                local t: KernelNumberTable? = outTables[i]
                if t == nil then
                    error(name .. ": output " .. tostring(i) .. " does not exist (outputs = " .. nOutputs .. ")", 2)
                end
                return t
            end,
            start = s,
            finish = e,
            numel = out1.numel,
            shape = table.clone(out1.shape),
            outputShapes = outShapes,
            inputShapes = inShapes,
            params = params,
        }
        local returned = table.pack(stored.forward(uctx))
        if returned.n ~= nOutputs then
            local hint = if returned.n > nOutputs then "; set outputs = " .. returned.n else ""
            error(name .. ": forward must return " .. nOutputs .. " output table(s), got " .. returned.n .. hint, 0)
        end
        for i = 1, nOutputs do
            local values = returned[i]
            if type(values) ~= "table" then
                error(name .. ": forward output " .. i .. " must be a number table, got " .. typeof(values), 0)
            end
            local out = kctx.outputs[i]
            local n = out.numel
            local from = if partitioned then math.min(s, n) else 0
            local stop = if partitioned then math.min(e, n) else n
            local label = if nOutputs == 1 then name .. ": forward" else name .. ": forward output " .. i
            writeSlice(out, values :: KernelNumberTable, from, stop - from, label)
        end
    end

    local signature: KernelSignature = {
        operation = name,
        dtype = dtype,
        device = Enums.Device.CPU,
        inputCount = nInputs,
        outputCount = nOutputs,
        kind = Enums.KernelKind.Generic,
    }
    local kernel: Kernel = {
        name = name,
        kind = Enums.KernelKind.Generic,
        signature = signature,
        canExecute = function(_self: Kernel, _context: KernelContext) return true end,
        execute = execute,
    }
    Registry.Register(kernel)

    local raw = function(...: Tensor | KernelParams): ...Tensor
        local argc = select("#", ...)
        local args = table.pack(...)
        if argc < nInputs then
            error(name .. ": expected " .. nInputs .. " tensor input(s), got " .. argc, 2)
        end
        if argc > nInputs + 1 then
            error(name .. ": too many arguments (expected " .. nInputs .. " tensor(s) and an optional params table)", 2)
        end
        local tensors: {Tensor} = table.create(nInputs)
        for i = 1, nInputs do
            local a = args[i]
            if not Tensor.is_tensor(a :: Tensor) then
                error(name .. ": argument " .. i .. " must be a tensor, got " .. typeof(a), 2)
            end
            tensors[i] = a :: Tensor
        end
        local params: KernelParams = stored.params
        if argc == nInputs + 1 then
            local p = args[argc]
            if type(p) ~= "table" or Tensor.is_tensor(p :: Tensor) then
                error(name .. ": trailing argument must be a params table", 2)
            end
            params = p :: KernelParams
        end
        local ectx: ExecutionContext = Context.Default()
        ectx.params = params
        if nOutputs == 1 then
            return Route.Execute(name, tensors, ectx)
        end
        return table.unpack(Route.ExecuteList(name, tensors, ectx))
    end
    return raw :: KernelCallableOf<O...>
end

-- Register a number-level kernel. The call returns one Tensor per table that
-- forward returns.
function Custom.Register<O...>(spec: KernelSpec<O...>): KernelCallableOf<O...>
    return register(spec, "RegisterKernel")
end

-- Router calls this when it builds an autograd edge for a custom op.
function Custom.MakeBackward(opName: string, inputs: {Tensor}, ctx: ExecutionContext, output: Tensor?): BackwardFn?
    local spec = specs[opName]
    if spec == nil then return nil end
    local backwardFn = spec.backward
    if backwardFn == nil then return nil end
    local runBackward: KernelBackward = backwardFn
    local nInputs = spec.inputs
    local nOutputs = spec.outputs or 1
    local outIndex = 1
    if output ~= nil and output._customOutputIndex ~= nil then
        outIndex = output._customOutputIndex
    end
    local ctxParams = ctx.params
    local params: KernelParams = if ctxParams ~= nil then ctxParams else spec.params
    return function(_self: Tensor, grad: Tensor): {Tensor?}
        local grads: {Tensor?} = table.create(nInputs)
        local readers: {KernelNumberTable?} = table.create(nInputs + 1)
        local inShapes: {Shape} = table.create(nInputs + 1)
        for i = 1, nInputs do
            local inp = inputs[i]
            readers[i] = readNumeric(inp)
            inShapes[i] = table.clone(inp.shape)
            if inp.requires_grad then
                grads[i] = Tensor.new(inp.shape, { dtype = inp.dtype })
            else
                grads[i] = nil
            end
        end
        -- Context order: forward inputs, then the incoming output grad at inputs + 1.
        readers[nInputs + 1] = readNumeric(grad)
        inShapes[nInputs + 1] = table.clone(grad.shape)
        local outTables: {KernelNumberTable} = {}
        local outShapes: {Shape} = {}
        for i = 1, nInputs do
            outTables[i] = {}
            outShapes[i] = table.clone(inputs[i].shape)
        end
        local uctx: KernelNumericContext = {
            input = function(i: number): KernelNumberTable
                local r: KernelNumberTable? = readers[i]
                if r == nil then
                    error(opName .. ": backward input " .. tostring(i) .. " does not exist (inputs = " .. (nInputs + 1) .. ")", 2)
                end
                return r
            end,
            output = function(i: number): KernelNumberTable
                local w: KernelNumberTable? = outTables[i]
                if w == nil then
                    error(opName .. ": backward output " .. tostring(i) .. " does not exist (outputs = " .. nInputs .. ")", 2)
                end
                return w
            end,
            outputIndex = outIndex,
            outputCount = nOutputs,
            start = 0,
            finish = grad.numel,
            numel = grad.numel,
            shape = table.clone(grad.shape),
            inputShapes = inShapes,
            outputShapes = outShapes,
            params = params,
        }
        local returned = table.pack(runBackward(uctx))
        if returned.n ~= nInputs then
            error(opName .. ": backward must return " .. nInputs .. " gradient table(s), got " .. returned.n, 2)
        end
        local results: {Tensor?} = table.create(nInputs)
        for i = 1, nInputs do
            local values = returned[i]
            if type(values) ~= "table" then
                error(opName .. ": backward gradient " .. i .. " must be a number table, got " .. typeof(values), 2)
            end
            local g = grads[i]
            if g ~= nil then
                local n = g.numel
                local src = table.create(n)
                for k = 0, n - 1 do
                    local v = (values :: KernelNumberTable)[k]
                    if v == nil then
                        error(opName .. ": backward did not write gradient index " .. tostring(k) .. " for input " .. i, 2)
                    end
                    src[k + 1] = v
                end
                if n > 0 then Store.storeSlice(g, 0, n, src) end
                results[i] = g
            end
        end
        return results
    end
end

return Custom
