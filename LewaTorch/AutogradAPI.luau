--!strict
-- LewaTorch.AutogradAPI  torch.autograd-compatible surface
-- grad, backward, Function (custom autograd), gradcheck, detect_anomaly.
local Types = require(script.Parent.Types)
local C = require(script.Parent.ExtraCommon)
local Backward = require(script.Parent.Autograd.Backward)
local Graph = require(script.Parent.Autograd.Graph)
local ConfigMod = C.Config
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue

export type TensorList = Tensor | {Tensor}
export type GradOptions = {
    allow_unused: boolean?,
    create_graph: boolean?,
    retain_graph: boolean?,
}
export type GradResult = Tensor? | {Tensor?}
export type TensorPack = { n: number, [number]: Tensor }
export type FunctionContext = {
    needs_input_grad: {boolean},
    saved_tensors: TensorPack?,
    save_for_backward: (...Tensor) -> TensorPack,
}
export type FunctionForward = (ctx: FunctionContext, ...Tensor) -> Tensor
export type FunctionBackward = (ctx: FunctionContext, grad: Tensor) -> (Tensor | {Tensor?})
export type FunctionObject = {
    _forward: FunctionForward,
    _backwardFn: FunctionBackward,
    apply: (self: FunctionObject, ...Tensor) -> Tensor,
}
export type AnomalyFn = () -> RuntimeValue?
export type AnomalyWrapper = (fn: AnomalyFn) -> RuntimeValue?

local M = {}

local function asList(v: TensorList?): {Tensor}
    if v == nil then return {} end
    if C.isTensor(v) then return { v :: Tensor } end
    if type(v) == "table" then
        local list = v :: {Tensor}
        local out: {Tensor} = {}
        for i = 1, #list do out[i] = list[i] end
        return out
    end
    return { v :: Tensor }
end

local function collectNodes(outs: {Tensor}): {Tensor}
    local seen: { [Tensor]: boolean } = {}
    local nodes: {Tensor} = {}
    for _, out in ipairs(outs) do
        if C.isTensor(out) then
            local ok, order = pcall(Graph.TopoSort, out)
            if ok and type(order) == "table" then
                local list = order :: {Tensor}
                for _, node in ipairs(list) do
                    if not seen[node] then
                        seen[node] = true
                        nodes[#nodes + 1] = node
                    end
                end
            end
        end
    end
    return nodes
end

-- Compute gradients of outputs w.r.t. inputs without leaving stale .grad values
-- behind on the graph. Returns one entry per input (nil for unused inputs when
-- allow_unused is true; for inputs that do not require grad the entry is nil).
local function computeGrads(outputs: TensorList, inputs: TensorList, gradOutputs: TensorList?, opts: GradOptions?): {Tensor?}
    if opts ~= nil and type(opts) ~= "table" then
        error("autograd.grad: opts must be a table, got " .. type(opts), 2)
    end
    if opts ~= nil then
        for _, key in ipairs({"allow_unused", "create_graph"}) do
            local v = (opts :: GradOptions)[key]
            if v ~= nil and type(v) ~= "boolean" then
                error("autograd.grad: opts." .. key .. " must be a boolean, got " .. type(v), 2)
            end
        end
    end
    local outs = asList(outputs)
    local ins = asList(inputs)
    assert(#outs > 0, "autograd.grad: outputs must not be empty")
    assert(#ins > 0, "autograd.grad: inputs must not be empty")
    local gos = asList(gradOutputs)
    assert(#gos == 0 or #gos == #outs, "autograd.grad: grad_outputs must match outputs length")
    local o: GradOptions = opts or {}
    local allowUnused = o.allow_unused == true
    local createGraph = o.create_graph == true
    for i, inp in ipairs(ins) do
        assert(C.isTensor(inp), "autograd.grad: inputs must be Tensors")
    end
    local nodes = collectNodes(outs)
    local savedGrad: { [Tensor]: Tensor? } = {}
    for _, node in ipairs(nodes) do
        savedGrad[node] = rawget(node, "grad") :: Tensor?
        rawset(node, "grad", nil)
    end
    local savedRetain: { [Tensor]: boolean? } = {}
    for _, inp in ipairs(ins) do
        if savedRetain[inp] == nil then
            savedRetain[inp] = rawget(inp, "_retain_grad")
            -- Only non-leaf nodes need the retain hook: Backward already stores leaf
            -- grads through accumGrad, and setting retain on a leaf would store twice.
            if inp.requires_grad and rawget(inp, "_backward") ~= nil then
                rawset(inp, "_retain_grad", true)
            end
        end
    end
    if createGraph and not ConfigMod.IsGradEnabled() then
        for _, node in ipairs(nodes) do rawset(node, "grad", savedGrad[node]) end
        for inp, flag in pairs(savedRetain) do rawset(inp, "_retain_grad", flag) end
        error("autograd.grad: create_graph=true needs grad enabled", 0)
    end
    local ok, err = pcall(function()
        for oi, out in ipairs(outs) do
            assert(C.isTensor(out), "autograd.grad: outputs must be Tensors")
            local go = gos[oi]
            if go == nil then
                if out.numel ~= 1 then
                    error("autograd.grad: grad_outputs must be given for non-scalar output " .. oi, 0)
                end
                Backward.Backward(out, { grad = nil, retainGraph = true, createGraph = createGraph })
            else
                assert(C.isTensor(go), "autograd.grad: grad_outputs must be Tensors")
                Backward.Backward(out, { grad = go, retainGraph = true, createGraph = createGraph })
            end
        end
    end)
    local results: {Tensor?} = {}
    if ok then
        for i, inp in ipairs(ins) do
            if inp.requires_grad then
                local g = rawget(inp, "grad") :: Tensor?
                if g ~= nil and not createGraph then
                    g = g:detach()
                end
                results[i] = g
            end
        end
    end
    for _, node in ipairs(nodes) do rawset(node, "grad", savedGrad[node]) end
    for inp, flag in pairs(savedRetain) do rawset(inp, "_retain_grad", flag) end
    if not ok then error(err, 0) end
    for i, inp in ipairs(ins) do
        if inp.requires_grad then
            if results[i] == nil and not allowUnused then
                error("autograd.grad: input " .. i .. " was not used in the graph (set allow_unused=true to get nil)", 0)
            end
        elseif not allowUnused then
            error("autograd.grad: input " .. i .. " does not require grad (set allow_unused=true to get nil)", 0)
        end
    end
    return results
end

function M.grad(outputs: TensorList, inputs: TensorList, grad_outputs: TensorList?, opts: GradOptions?): GradResult
    local single = C.isTensor(inputs)
    local res = computeGrads(outputs, inputs, grad_outputs, opts)
    if single then return res[1] end
    return res
end

function M.backward(tensors: TensorList, grad_tensors: TensorList?, opts: GradOptions?): ()
    if opts ~= nil and type(opts) ~= "table" then
        error("autograd.backward: opts must be a table, got " .. type(opts), 2)
    end
    if opts ~= nil then
        for _, key in ipairs({"retain_graph", "create_graph"}) do
            local v = (opts :: GradOptions)[key]
            if v ~= nil and type(v) ~= "boolean" then
                error("autograd.backward: opts." .. key .. " must be a boolean, got " .. type(v), 2)
            end
        end
    end
    local outs = asList(tensors)
    local gos = asList(grad_tensors)
    assert(#outs > 0, "autograd.backward: tensors must not be empty")
    assert(#gos == 0 or #gos == #outs, "autograd.backward: grad_tensors must match tensors length")
    local o: GradOptions = opts or {}
    local retainAll = o.retain_graph == true or o.create_graph == true
    local createGraph = o.create_graph == true
    for i, out in ipairs(outs) do
        assert(C.isTensor(out), "autograd.backward: tensors must be Tensors")
        local retain = retainAll or i < #outs
        local go = gos[i]
        if go == nil then
            if out.numel ~= 1 then
                error("autograd.backward: grad_tensors must be given for non-scalar output " .. i, 0)
            end
            Backward.Backward(out, { retainGraph = retain, createGraph = createGraph })
        else
            assert(C.isTensor(go), "autograd.backward: grad_tensors must be Tensors")
            Backward.Backward(out, { grad = go, retainGraph = retain, createGraph = createGraph })
        end
    end
end

-- Custom autograd Function ------------------------------------------------
local FunctionMeta = {}
FunctionMeta.__index = FunctionMeta

local FunctionNS = {}
FunctionNS.__index = FunctionNS

local FunctionNSModule = {
    new = function(forward: FunctionForward, backward: FunctionBackward): FunctionObject
        return FunctionNS.new(forward, backward)
    end,
}

function FunctionNS.new(forward: FunctionForward, backward: FunctionBackward): FunctionObject
    assert(type(forward) == "function" and type(backward) == "function",
        "autograd.Function.new expects forward and backward functions")
    return setmetatable({ _forward = forward, _backwardFn = backward }, FunctionMeta) :: FunctionObject
end

setmetatable(FunctionNS, {
    __call = function(_: typeof(FunctionNSModule), forward: FunctionForward, backward: FunctionBackward): FunctionObject
        return FunctionNS.new(forward, backward)
    end,
})

function FunctionMeta.apply(self: FunctionObject, ...: Tensor): Tensor
    local inputs = table.pack(...) :: TensorPack
    local ctx = {} :: FunctionContext
    ctx.needs_input_grad = {}
    local anyGrad = false
    for i = 1, inputs.n do
        local v = inputs[i]
        local rg = C.isTensor(v) and v.requires_grad == true
        ctx.needs_input_grad[i] = rg
        if rg then anyGrad = true end
    end
    ctx.save_for_backward = function(...: Tensor): TensorPack
        local saved = table.pack(...) :: TensorPack
        ctx.saved_tensors = saved
        return saved
    end
    local out = self._forward(ctx, table.unpack(inputs, 1, inputs.n))
    assert(C.isTensor(out), "autograd.Function: forward must return a Tensor")
    if not anyGrad or not ConfigMod.IsGradEnabled() then
        return out
    end
    local parents: {Tensor} = {}
    local parentIdx: {number} = {}
    for i = 1, inputs.n do
        local v = inputs[i]
        if C.isTensor(v) and v.requires_grad then
            parents[#parents + 1] = v
            parentIdx[#parentIdx + 1] = i
        end
    end
    C.attachBackward(out, parents, "Function", function(_: Tensor, grad: Tensor): {Tensor?}
        -- Pack the backward call so PyTorch-style multiple returns (one grad per input)
        -- are collected instead of silently keeping only the first value.
        local packed = table.pack(self._backwardFn(ctx, grad))
        local res: Tensor? | {Tensor?} = if packed.n > 1 then { table.unpack(packed, 1, packed.n) } else packed[1]
        local perParent: {Tensor?} = {}
        if C.isTensor(res) then
            local resT = res :: Tensor
            if #parents == 1 then
                perParent[1] = resT
            else
                error("autograd.Function: backward must return one gradient per input", 0)
            end
        elseif type(res) == "table" then
            local list = res :: {Tensor?}
            if #list == inputs.n then
                for pi, origIdx in ipairs(parentIdx) do perParent[pi] = list[origIdx] end
            elseif #list == #parents then
                for pi = 1, #parents do perParent[pi] = list[pi] end
            else
                error(string.format("autograd.Function: backward returned %d gradient(s) for %d input(s) (%d requiring grad); return one gradient per input", #list, inputs.n, #parents), 0)
            end
        else
            error("autograd.Function: backward must return a gradient or a table of gradients", 0)
        end
        for pi, pg in ipairs(perParent) do
            if pg ~= nil then
                if not C.isTensor(pg) then
                    error("autograd.Function: backward gradient for input " .. pi .. " must be a Tensor or nil, got " .. typeof(pg), 0)
                end
                local parent = parents[pi]
                local shapeOk = #pg.shape == #parent.shape
                if shapeOk then
                    for d = 1, #parent.shape do
                        if pg.shape[d] ~= parent.shape[d] then shapeOk = false break end
                    end
                end
                if not shapeOk then
                    error("autograd.Function: backward gradient for input " .. pi .. " has shape {" .. table.concat(pg.shape, ", ") .. "}, expected {" .. table.concat(parent.shape, ", ") .. "}", 0)
                end
            end
        end
        return perParent
    end)
    return out
end

-- Supports both Function.apply(forward, backward, ...) and obj:apply(...) /
-- Function.apply(obj, ...).
function FunctionNS.apply(forwardOrObj: FunctionForward | FunctionObject, backwardOrArg: FunctionBackward | Tensor?, ...: Tensor): Tensor
    if type(forwardOrObj) == "function" and type(backwardOrArg) == "function" then
        return FunctionNS.new(forwardOrObj :: FunctionForward, backwardOrArg :: FunctionBackward):apply(...)
    end
    if type(forwardOrObj) == "table" then
        return (forwardOrObj :: FunctionObject):apply(backwardOrArg :: Tensor, ...)
    end
    error("autograd.Function.apply expects (forward, backward, ...) or (fnObject, ...)")
end

function M.gradcheck(fn: (...Tensor) -> Tensor, inputs: TensorList, eps: number?, atol: number?, rtol: number?): boolean
    assert(type(fn) == "function", "gradcheck: fn must be a function")
    local given = asList(inputs)
    assert(#given > 0, "gradcheck: inputs must not be empty")
    local allDouble = true
    for _, inp in ipairs(given) do
        assert(C.isTensor(inp), "gradcheck: inputs must be Tensors")
        if string.find(tostring(inp.dtype), "Float64", 1, true) == nil then allDouble = false end
    end
    -- Float32 values are rounded to about 1e-7 relative; a 1e-6 finite difference
    -- then amplifies rounding noise to ~0.1, so single precision needs a wider step.
    local e = eps
    local at = atol
    local rt = rtol
    if e == nil then
        if allDouble then e = 1e-6 else e = 1e-3 end
    end
    if at == nil then
        if allDouble then at = 1e-4 else at = 1e-3 end
    end
    if rt == nil then
        if allDouble then rt = 1e-3 else rt = 5e-3 end
    end
    assert(type(e) == "number" and e > 0, "gradcheck: eps must be positive")
    local analyticIns: {Tensor} = {}
    for i, inp in ipairs(given) do
        local clone = inp:detach():clone()
        clone:requires_grad_(true)
        analyticIns[i] = clone
    end
    local function evalSum(args: {Tensor}): number
        local out = fn(table.unpack(args, 1, #args))
        assert(C.isTensor(out), "gradcheck: fn must return a Tensor")
        local outT = out :: Tensor
        if outT.numel == 1 then return outT:item() end
        return outT:sum():item()
    end
    local out = fn(table.unpack(analyticIns, 1, #analyticIns))
    assert(C.isTensor(out), "gradcheck: fn must return a Tensor")
    local outT = out :: Tensor
    local seed = if outT.numel == 1 then outT else outT:sum()
    local grads = computeGrads(seed, analyticIns, nil, nil)
    for i, inp in ipairs(analyticIns) do
        local g = grads[i]
        assert(g ~= nil, "gradcheck: no gradient for input " .. i)
        local gT = g :: Tensor
        local gv = gT:to_table()
        local baseVals = given[i]:to_table()
        assert(#gv == #baseVals, "gradcheck: gradient size mismatch for input " .. i)
        for k = 1, #baseVals do
            local argsPlus: {Tensor} = {}
            local argsMinus: {Tensor} = {}
            for j = 1, #given do argsPlus[j] = given[j]:detach():clone() end
            for j = 1, #given do argsMinus[j] = given[j]:detach():clone() end
            argsPlus[i]:set_flat_(k, baseVals[k] + e)
            argsMinus[i]:set_flat_(k, baseVals[k] - e)
            local plusVal: number? = nil
            local minusVal: number? = nil
            ConfigMod.DoWithGrad(false, function()
                plusVal = evalSum(argsPlus)
                minusVal = evalSum(argsMinus)
            end)
            local numeric = ((plusVal :: number) - (minusVal :: number)) / (2 * e)
            local a = gv[k]
            local tol = at + rt * math.max(math.abs(a), math.abs(numeric))
            if math.abs(a - numeric) > tol then
                error(string.format(
                    "gradcheck failed at input %d element %d: analytic=%g numeric=%g (atol=%g rtol=%g)",
                    i, k, a, numeric, at, rt), 0)
            end
        end
    end
    return true
end

function M.detect_anomaly(fn: AnomalyFn?): AnomalyWrapper | RuntimeValue?
    if fn == nil then
        return function(f: AnomalyFn): RuntimeValue?
            return M.detect_anomaly(f) :: RuntimeValue?
        end
    end
    assert(type(fn) == "function", "detect_anomaly: expected a function")
    local prev = ConfigMod.IsAnomalyEnabled()
    ConfigMod.SetAnomalyEnabled(true)
    local packed = table.pack(pcall(fn))
    ConfigMod.SetAnomalyEnabled(prev)
    if not packed[1] then error(packed[2], 0) end
    return table.unpack(packed, 2, packed.n)
end

FunctionNS.Function = FunctionNS
M.Function = FunctionNS

return M
