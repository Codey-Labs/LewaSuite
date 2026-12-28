--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Utils  torch.nn.utils-compatible helpers
--
-- prune, parametrize, weight_norm, spectral_norm and fuse_modules.
-- Parametrizations and pruning use forward pre-hooks stored on the
-- module as `_forwardPreHooks`: Module.__call calls each hook with
-- (module, input) and uses a non-nil return as the replacement input.
-- Tensor writes that must not build a graph run under grad disabled.
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.Parent.ExtraCommon)
local ConfigMod = C.Config
local Types = C.Types
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue

export type ForwardPreHook = (mod: ModuleLike, input: RuntimeValue) -> RuntimeValue?
export type Parametrization = ((input: Tensor) -> Tensor) | { forward: (self: Parametrization, input: Tensor) -> Tensor } | { __call: (self: Parametrization, input: Tensor) -> Tensor }
export type ParametrizationState = {
    parametrization: Parametrization,
    originalName: string,
    hook: ForwardPreHook,
}
export type WeightNormState = {
    name: string,
    gName: string,
    vName: string,
    dim1: number,
    shape: {number},
    gShape: {number},
    hook: ForwardPreHook,
}
export type SpectralNormState = {
    mod: ModuleLike,
    name: string,
    originalName: string,
    uName: string,
    vName: string,
    dim1: number,
    shape: {number},
    nPower: number,
    eps: number,
    uVals: {number},
    vVals: {number},
    uDtype: Types.DType,
    vDtype: Types.DType,
    hook: ForwardPreHook,
}
export type ModuleLike = {
    _parameters: {[string]: Tensor}?,
    _buffers: {[string]: Tensor}?,
    _modules: {[string]: ModuleLike}?,
    _forwardPreHooks: {ForwardPreHook}?,
    _pruneHooks: {[string]: ForwardPreHook}?,
    _parametrizations: {[string]: ParametrizationState}?,
    _weightNorm: {[string]: WeightNormState}?,
    _spectralNorm: {[string]: SpectralNormState}?,
    register_buffer: ((self: ModuleLike, name: string, tensor: Tensor) -> ())?,
    register_parameter: ((self: ModuleLike, name: string, tensor: Tensor) -> ())?,
    named_parameters: ((self: ModuleLike) -> {[string]: Tensor})?,
    forward: ((self: ModuleLike, ...RuntimeValue) -> RuntimeValue)?,
    train: ((self: ModuleLike, mode: boolean?) -> ())?,
    is_training: ((self: ModuleLike) -> boolean)?,
}

local M = {}

--////////////////////////////////////////////////////////////////////
-- small helpers
--////////////////////////////////////////////////////////////////////

local function tensorValues(t: Tensor): {number}
    return C.flatTable(t)
end

local function writeTensor(t: Tensor, values: {number})
    local st = C.stridesOf(t.shape)
    for i = 1, #values do
        t:set_(C.coordOf(i - 1, t.shape, st), values[i])
    end
end

local function copyValuesInPlace(dst: Tensor, values: {number})
    local dt = dst.dtype
    ConfigMod.DoWithGrad(false, function()
        local src = C.fromFlat(dst.shape, values, dt)
        local ok = pcall(function() dst:copy_(src) end)
        if not ok then writeTensor(dst, values) end
    end)
end

local function sameShape(a: Tensor?, b: Tensor?): boolean
    if a == nil or b == nil or #a.shape ~= #b.shape then return false end
    for i = 1, #a.shape do
        if a.shape[i] ~= b.shape[i] then return false end
    end
    return true
end

local function addPreHook(mod: ModuleLike, fn: ForwardPreHook): ForwardPreHook
    mod._forwardPreHooks = mod._forwardPreHooks or {}
    local hooks = mod._forwardPreHooks
    hooks[#hooks + 1] = fn
    return fn
end

local function removePreHook(mod: ModuleLike, fn: ForwardPreHook): ()
    local hooks = mod._forwardPreHooks
    if hooks == nil then return end
    for i = #hooks, 1, -1 do
        if hooks[i] == fn then table.remove(hooks, i) end
    end
end

local function resolveDim1(dim: number?, ndim: number, name: string): number
    -- dim 0 is accepted as an alias for the first dim (PyTorch's 0-based default);
    -- all other dims follow the library's 1-based convention.
    if dim == nil or dim == 0 then return 1 end
    return C.dim(dim, ndim, name)
end

local function requireParam(mod: ModuleLike, name: string, who: string): Tensor
    assert(type(mod) == "table" and type(mod._parameters) == "table",
        who .. ": expected a Module")
    local p = mod._parameters[name]
    assert(p ~= nil, string.format("%s: module has no parameter '%s'", who, tostring(name)))
    return p
end

local function parseAmount(amount: number, total: number, who: string): number
    assert(type(amount) == "number" and amount == amount,
        who .. ": amount must be a number, got " .. type(amount))
    assert(amount >= 0, who .. ": amount must be >= 0, got " .. tostring(amount))
    if amount <= 1 then
        return math.floor(amount * total + 0.5)
    end
    assert(amount % 1 == 0, who .. ": amount > 1 must be a whole number, got " .. tostring(amount))
    assert(amount <= total, string.format("%s: amount %d exceeds %d prunable entries", who, amount, total))
    return amount
end

local function smallestIndices(importance: {number}, count: number): {number}
    local idx = table.create(#importance)
    for i = 1, #importance do idx[i] = i end
    table.sort(idx, function(a: number, b: number): boolean
        if importance[a] ~= importance[b] then return importance[a] < importance[b] end
        return a < b
    end)
    local out = {}
    for i = 1, math.min(count, #idx) do out[i] = idx[i] end
    return out
end

--////////////////////////////////////////////////////////////////////
-- prune
--////////////////////////////////////////////////////////////////////

local prune = {}
M.prune = prune

local function applyMask(mod: ModuleLike, name: string): ()
    local p = mod._parameters[name]
    local mask = mod._buffers and mod._buffers[name .. "_mask"]
    if p == nil or mask == nil then return end
    local mv = tensorValues(mask)
    local pv = tensorValues(p)
    local changed = false
    for i = 1, #pv do
        local keep = mv[i]
        if keep == 0 or keep == false then
            if pv[i] ~= 0 then pv[i] = 0; changed = true end
        end
    end
    if changed then
        copyValuesInPlace(p, pv)
    end
end

local function registerMask(mod: ModuleLike, name: string, mask: Tensor): ModuleLike
    -- Re-registering a pruned parameter replaces the previous mask and hook.
    if prune.is_pruned(mod) and mod._buffers[name .. "_mask"] ~= nil then
        prune.remove(mod, name)
    end
    local p = requireParam(mod, name, "prune")
    assert(sameShape(p, mask), string.format("prune: mask shape [%s] does not match parameter '%s' shape [%s]",
        table.concat(mask.shape, ","), tostring(name), table.concat(p.shape, ",")))
    mod._pruneHooks = mod._pruneHooks or {}
    local maskName = name .. "_mask"
    mod:register_buffer(maskName, mask)
    local function hook(m: ModuleLike, _input: RuntimeValue): RuntimeValue?
        applyMask(m, name)
        return nil
    end
    addPreHook(mod, hook)
    mod._pruneHooks[name] = hook
    applyMask(mod, name)
    return mod
end

local function maskFromZeroList(shape: {number}, n: number, zeroList: {number}): Tensor
    local vals = table.create(n, 1)
    for _, idx in ipairs(zeroList) do
        if idx >= 1 and idx <= n then vals[idx] = 0 end
    end
    return C.fromFlat(shape, vals, C.Enums.DType.Float32)
end

local function dispatchHooks(mod: ModuleLike): {[string]: ForwardPreHook}
    mod._pruneHooks = mod._pruneHooks or {}
    return mod._pruneHooks
end

function prune.random_unstructured(mod: ModuleLike, name: string, amount: number, dim: number?): ModuleLike
    local p = requireParam(mod, name, "prune.random_unstructured")
    local n = p.numel
    if dim ~= nil then
        local d1 = resolveDim1(dim, p.ndim, "prune.random_unstructured")
        local size = p.shape[d1]
        local count = parseAmount(amount, size, "prune.random_unstructured")
        local imp = table.create(size)
        for i = 1, size do imp[i] = math.random() end
        local picked = smallestIndices(imp, count)
        local sel = {}
        for _, s in ipairs(picked) do sel[s] = true end
        local vals = table.create(n, 1)
        local st = C.stridesOf(p.shape)
        for flat = 0, n - 1 do
            local coord = C.coordOf(flat, p.shape, st)
            if sel[coord[d1]] then vals[flat + 1] = 0 end
        end
        return registerMask(mod, name, C.fromFlat(p.shape, vals, C.Enums.DType.Float32))
    end
    local count = parseAmount(amount, n, "prune.random_unstructured")
    local imp = table.create(n)
    for i = 1, n do imp[i] = math.random() end
    local picked = smallestIndices(imp, count)
    return registerMask(mod, name, maskFromZeroList(p.shape, n, picked))
end

function prune.l1_unstructured(mod: ModuleLike, name: string, amount: number, dim: number?): ModuleLike
    local p = requireParam(mod, name, "prune.l1_unstructured")
    local vals = tensorValues(p)
    local n = p.numel
    if dim ~= nil then
        local d1 = resolveDim1(dim, p.ndim, "prune.l1_unstructured")
        local size = p.shape[d1]
        local st = C.stridesOf(p.shape)
        local imp = table.create(size, 0)
        for flat = 0, n - 1 do
            local coord = C.coordOf(flat, p.shape, st)
            imp[coord[d1]] += math.abs(vals[flat + 1])
        end
        local count = parseAmount(amount, size, "prune.l1_unstructured")
        local picked = smallestIndices(imp, count)
        local sel = {}
        for _, s in ipairs(picked) do sel[s] = true end
        local maskVals = table.create(n, 1)
        for flat = 0, n - 1 do
            local coord = C.coordOf(flat, p.shape, st)
            if sel[coord[d1]] then maskVals[flat + 1] = 0 end
        end
        return registerMask(mod, name, C.fromFlat(p.shape, maskVals, C.Enums.DType.Float32))
    end
    local imp = table.create(n)
    for i = 1, n do imp[i] = math.abs(vals[i]) end
    local count = parseAmount(amount, n, "prune.l1_unstructured")
    local picked = smallestIndices(imp, count)
    return registerMask(mod, name, maskFromZeroList(p.shape, n, picked))
end

function prune.ln_structured(mod: ModuleLike, name: string, amount: number, n: number, dim: number | {number}): ModuleLike
    local p = requireParam(mod, name, "prune.ln_structured")
    assert(type(n) == "number" and n > 0, "prune.ln_structured: n must be a positive number")
    local rawDims = if type(dim) == "table" then dim else { dim }
    assert(#rawDims >= 1, "prune.ln_structured: dim is required")
    local fixedDims = table.create(#rawDims)
    for i = 1, #rawDims do fixedDims[i] = if rawDims[i] == 0 then 1 else rawDims[i] end
    local dims = C.dimList(fixedDims, p.ndim, "prune.ln_structured")
    local vals = tensorValues(p)
    local numel = p.numel
    local st = C.stridesOf(p.shape)
    -- Only single-dim structured pruning is supported for importance selection.
    assert(#dims == 1, "prune.ln_structured: exactly one dim is supported")
    local d1 = dims[1]
    local size = p.shape[d1]
    local imp = table.create(size, 0)
    for flat = 0, numel - 1 do
        local coord = C.coordOf(flat, p.shape, st)
        local a = math.abs(vals[flat + 1])
        local d = coord[d1]
        if n == math.huge then
            if a > imp[d] then imp[d] = a end
        else
            imp[d] += a ^ n
        end
    end
    if n ~= math.huge then
        for d = 1, size do imp[d] = imp[d] ^ (1 / n) end
    end
    local count = parseAmount(amount, size, "prune.ln_structured")
    local picked = smallestIndices(imp, count)
    local sel = {}
    for _, s in ipairs(picked) do sel[s] = true end
    local maskVals = table.create(numel, 1)
    for flat = 0, numel - 1 do
        local coord = C.coordOf(flat, p.shape, st)
        if sel[coord[d1]] then maskVals[flat + 1] = 0 end
    end
    return registerMask(mod, name, C.fromFlat(p.shape, maskVals, C.Enums.DType.Float32))
end

function prune.custom_from_mask(mod: ModuleLike, name: string, mask: Tensor): ModuleLike
    local p = requireParam(mod, name, "prune.custom_from_mask")
    C.check(mask, "prune.custom_from_mask")
    assert(sameShape(p, mask), string.format("prune.custom_from_mask: mask shape [%s] does not match parameter '%s' shape [%s]",
        table.concat(mask.shape, ","), tostring(name), table.concat(p.shape, ",")))
    local mv = tensorValues(mask)
    local vals = table.create(#mv)
    for i = 1, #mv do
        local v = mv[i]
        vals[i] = if v ~= 0 and v ~= false then 1 else 0
    end
    return registerMask(mod, name, C.fromFlat(p.shape, vals, C.Enums.DType.Float32))
end

function prune.remove(mod: ModuleLike, name: string): ModuleLike
    local p = mod._parameters and mod._parameters[name]
    assert(p ~= nil, string.format("prune.remove: module has no parameter '%s'", tostring(name)))
    local hooks = dispatchHooks(mod)
    local hook = hooks[name]
    if hook ~= nil then
        removePreHook(mod, hook)
        hooks[name] = nil
    end
    local maskName = name .. "_mask"
    if mod._buffers ~= nil then
        mod._buffers[maskName] = nil
    end
    rawset(mod, maskName, nil)
    return mod
end

function prune.is_pruned(mod: ModuleLike): boolean
    if type(mod) ~= "table" or type(mod._buffers) ~= "table" then return false end
    for key in pairs(mod._buffers) do
        if type(key) == "string" and #key >= 5 and string.sub(key, -5) == "_mask" then
            return true
        end
    end
    return false
end

--////////////////////////////////////////////////////////////////////
-- parametrize
--////////////////////////////////////////////////////////////////////

local parametrize = {}
M.parametrize = parametrize

local function callParametrization(p: Parametrization, x: Tensor): Tensor
    if type(p) == "function" then
        return p(x)
    end
    if type(p) == "table" then
        if type(p.forward) == "function" then
            return p:forward(x)
        end
        local mt = getmetatable(p)
        if type(mt) == "table" and mt.__call ~= nil then
            return p(x)
        end
    end
    error("parametrize: parametrization must be a function, a table with forward, or a callable table", 2)
end

function parametrize.register_parametrization(mod: ModuleLike, tensorName: string, parametrization: Parametrization): ModuleLike
    local original = requireParam(mod, tensorName, "parametrize.register_parametrization")
    mod._parametrizations = mod._parametrizations or {}
    assert(mod._parametrizations[tensorName] == nil,
        "parametrize.register_parametrization: parameter '" .. tostring(tensorName) .. "' is already parametrized")
    local originalName = tensorName .. "_original"
    assert(mod._parameters[originalName] == nil,
        "parametrize.register_parametrization: a parameter named '" .. originalName .. "' already exists")
    -- Move the trainable tensor to <name>_original; the working <name> is recomputed each forward.
    mod._parameters[tensorName] = nil
    mod._parameters[originalName] = original
    original._lewaTorchRole = 'parameter'
    rawset(mod, originalName, original)
    local initial = callParametrization(parametrization, original)
    assert(C.isTensor(initial), "parametrize.register_parametrization: parametrization must return a Tensor")
    mod._parameters[tensorName] = initial
    rawset(mod, tensorName, initial)
    local state = { parametrization = parametrization, originalName = originalName }
    local function hook(m: ModuleLike, _input: RuntimeValue): RuntimeValue?
        local st = m._parametrizations and m._parametrizations[tensorName]
        local orig = m._parameters[state.originalName]
        if st == nil or orig == nil then return nil end
        local computed = callParametrization(st.parametrization, orig)
        if C.isTensor(computed) then
            m._parameters[tensorName] = computed
            rawset(m, tensorName, computed)
        end
        return nil
    end
    state.hook = hook
    mod._parametrizations[tensorName] = state
    addPreHook(mod, hook)
    return mod
end

function parametrize.is_parametrized(mod: ModuleLike, tensorName: string?): boolean
    if type(mod) ~= "table" or type(mod._parametrizations) ~= "table" then return false end
    if tensorName == nil then
        return next(mod._parametrizations) ~= nil
    end
    return mod._parametrizations[tensorName] ~= nil
end

function parametrize.remove_parametrizations(mod: ModuleLike, tensorName: string, leaveParametrized: boolean?): ModuleLike
    local states = mod._parametrizations
    local state = if states ~= nil then states[tensorName] else nil
    assert(state ~= nil, string.format("parametrize.remove_parametrizations: parameter '%s' is not parametrized", tostring(tensorName)))
    local original = mod._parameters[state.originalName]
    assert(original ~= nil, "parametrize.remove_parametrizations: original parameter is missing")
    if leaveParametrized ~= false then
        local current = mod._parameters[tensorName]
        if current == nil then
            current = callParametrization(state.parametrization, original)
        end
        if C.isTensor(current) then
            copyValuesInPlace(original, tensorValues(current))
        end
    end
    removePreHook(mod, state.hook)
    states[tensorName] = nil
    mod._parameters[state.originalName] = nil
    rawset(mod, state.originalName, nil)
    mod._parameters[tensorName] = original
    original._lewaTorchRole = 'parameter'
    rawset(mod, tensorName, original)
    return mod
end

--////////////////////////////////////////////////////////////////////
-- weight_norm
--////////////////////////////////////////////////////////////////////

local function sliceNorms(shape: {number}, vals: {number}, dim1: number): {number}
    local size = shape[dim1]
    local sq = table.create(size, 0)
    local st = C.stridesOf(shape)
    for flat = 0, #vals - 1 do
        local coord = C.coordOf(flat, shape, st)
        local d = coord[dim1]
        sq[d] += vals[flat + 1] * vals[flat + 1]
    end
    for d = 1, size do sq[d] = math.sqrt(sq[d]) end
    return sq
end

local function weightGShape(shape: {number}, dim1: number): {number}
    local g = table.create(#shape, 1)
    g[dim1] = shape[dim1]
    return g
end

local function makeWeightNormWorking(mod: ModuleLike, state: WeightNormState): Tensor?
    local g = mod._parameters[state.gName]
    local v = mod._parameters[state.vName]
    if g == nil or v == nil then return nil end
    local vv = tensorValues(v)
    local norms = sliceNorms(state.shape, vv, state.dim1)
    for i = 1, #norms do
        if norms[i] < 1e-12 then norms[i] = 1e-12 end
    end
    local normT = C.fromFlat(state.gShape, norms, v.dtype)
    local normExp = normT:expand(state.shape)
    local gExp = g:expand(state.shape)
    local computed = v:div(normExp):mul(gExp)
    mod._parameters[state.name] = computed
    rawset(mod, state.name, computed)
    return computed
end

function M.weight_norm(mod: ModuleLike, name: string?, dim: number?): ModuleLike
    name = name or "weight"
    local weight = requireParam(mod, name, "weight_norm")
    assert(weight.ndim >= 2, "weight_norm: expects weight tensor with ndim >= 2, got " .. tostring(weight.ndim))
    mod._weightNorm = mod._weightNorm or {}
    assert(mod._weightNorm[name] == nil, "weight_norm: parameter '" .. name .. "' already has weight_norm applied")
    local dim1 = resolveDim1(dim, weight.ndim, "weight_norm")
    local gName, vName = name .. "_g", name .. "_v"
    assert(mod._parameters[gName] == nil and mod._parameters[vName] == nil,
        "weight_norm: parameters named " .. gName .. "/" .. vName .. " already exist")
    local shape = table.clone(weight.shape)
    local gShape = weightGShape(shape, dim1)
    local vals = tensorValues(weight)
    local norms = sliceNorms(shape, vals, dim1)
    -- weight_g: one scale per slice along dim; weight_v: the original direction values.
    local g = C.fromFlat(gShape, norms, weight.dtype)
    g.requires_grad = true
    local v = C.fromFlat(shape, vals, weight.dtype)
    v.requires_grad = true
    mod._parameters[name] = nil
    rawset(mod, name, nil)
    mod:register_parameter(gName, g)
    mod:register_parameter(vName, v)
    local state = {
        name = name, gName = gName, vName = vName, dim1 = dim1, shape = shape, gShape = gShape,
    }
    local function hook(m: ModuleLike, _input: RuntimeValue): RuntimeValue?
        local st = m._weightNorm and m._weightNorm[name]
        if st == nil then return nil end
        makeWeightNormWorking(m, st)
        return nil
    end
    state.hook = hook
    mod._weightNorm[name] = state
    addPreHook(mod, hook)
    makeWeightNormWorking(mod, state)
    return mod
end

function M.remove_weight_norm(mod: ModuleLike, name: string?): ModuleLike
    name = name or "weight"
    local state = mod._weightNorm and mod._weightNorm[name]
    assert(state ~= nil, "remove_weight_norm: parameter '" .. tostring(name) .. "' does not have weight_norm applied")
    local current = mod._parameters[name]
    local vals
    if current ~= nil and current.numel == C.prod(state.shape) then
        vals = tensorValues(current)
    else
        current = makeWeightNormWorking(mod, state)
        vals = tensorValues(current)
    end
    local restored = C.fromFlat(state.shape, vals, mod._parameters[state.vName].dtype)
    restored.requires_grad = true
    removePreHook(mod, state.hook)
    mod._weightNorm[name] = nil
    mod._parameters[state.gName] = nil
    rawset(mod, state.gName, nil)
    mod._parameters[state.vName] = nil
    rawset(mod, state.vName, nil)
    mod:register_parameter(name, restored)
    return mod
end

--////////////////////////////////////////////////////////////////////
-- spectral_norm
--////////////////////////////////////////////////////////////////////

local function matrixDims(shape: {number}, dim1: number): (number, number)
    local rows = shape[dim1]
    local cols = 1
    for i = 1, #shape do
        if i ~= dim1 then cols *= shape[i] end
    end
    return rows, cols
end

local function matrixFrom(shape: {number}, vals: {number}, dim1: number, rows: number, cols: number): {{number}}
    local mat = table.create(rows)
    for r = 1, rows do
        mat[r] = table.create(cols, 0)
    end
    local st = C.stridesOf(shape)
    for flat = 0, #vals - 1 do
        local coord = C.coordOf(flat, shape, st)
        local r = coord[dim1]
        local c = 0
        for d = 1, #shape do
            if d ~= dim1 then
                c = c * shape[d] + (coord[d] - 1)
            end
        end
        mat[r][c + 1] = vals[flat + 1]
    end
    return mat
end

local function normalizeVec(vec: {number})
    local s = 0
    for i = 1, #vec do s += vec[i] * vec[i] end
    s = math.sqrt(s)
    if s < 1e-12 then
        return false
    end
    for i = 1, #vec do vec[i] /= s end
    return true
end

local function computeSpectral(state: SpectralNormState): number
    local mod = state.mod
    local w = mod._parameters[state.originalName]
    local wv = tensorValues(w)
    local rows, cols = matrixDims(state.shape, state.dim1)
    local mat = matrixFrom(state.shape, wv, state.dim1, rows, cols)
    local u = state.uVals
    local v = state.vVals
    for _ = 1, state.nPower do
        local newU = table.create(rows, 0)
        for r = 1, rows do
            local acc = 0
            local row = mat[r]
            for c = 1, cols do acc += row[c] * v[c] end
            newU[r] = acc
        end
        if not normalizeVec(newU) then
            for r = 1, rows do newU[r] = 0 end
            newU[1] = 1
        end
        u = newU
        local newV = table.create(cols, 0)
        for c = 1, cols do
            local acc = 0
            for r = 1, rows do acc += mat[r][c] * u[r] end
            newV[c] = acc
        end
        if not normalizeVec(newV) then
            for c = 1, cols do newV[c] = 0 end
            newV[1] = 1
        end
        v = newV
    end
    local sigma = 0
    for r = 1, rows do
        local acc = 0
        local row = mat[r]
        for c = 1, cols do acc += row[c] * v[c] end
        sigma += acc * u[r]
    end
    sigma = math.max(math.abs(sigma), state.eps)
    state.uVals = u
    state.vVals = v
    return sigma
end

local function spectralWorking(mod: ModuleLike, state: SpectralNormState): Tensor?
    local w = mod._parameters[state.originalName]
    if w == nil then return nil end
    local sigma = computeSpectral(state)
    local uT = C.fromFlat({ #state.uVals }, state.uVals, state.uDtype)
    local vT = C.fromFlat({ #state.vVals }, state.vVals, state.vDtype)
    ConfigMod.DoWithGrad(false, function()
        local bu = mod._buffers[state.uName]
        if bu ~= nil then
            local ok = pcall(function() bu:copy_(uT) end)
            if not ok then writeTensor(bu, state.uVals) end
        end
        local bv = mod._buffers[state.vName]
        if bv ~= nil then
            local ok = pcall(function() bv:copy_(vT) end)
            if not ok then writeTensor(bv, state.vVals) end
        end
    end)
    local computed = w:div(sigma)
    mod._parameters[state.name] = computed
    rawset(mod, state.name, computed)
    return computed
end

function M.spectral_norm(mod: ModuleLike, name: string?, n_power_iterations: number?, eps: number?, dim: number?): ModuleLike
    name = name or "weight"
    local weight = requireParam(mod, name, "spectral_norm")
    assert(weight.ndim >= 2, "spectral_norm: expects weight tensor with ndim >= 2, got " .. tostring(weight.ndim))
    local nPower = n_power_iterations or 1
    assert(type(nPower) == "number" and nPower >= 0 and nPower % 1 == 0,
        "spectral_norm: n_power_iterations must be a non-negative integer")
    local epsV = eps or 1e-12
    assert(type(epsV) == "number" and epsV > 0, "spectral_norm: eps must be > 0")
    local dim1 = resolveDim1(dim, weight.ndim, "spectral_norm")
    mod._spectralNorm = mod._spectralNorm or {}
    assert(mod._spectralNorm[name] == nil, "spectral_norm: parameter '" .. name .. "' already has spectral_norm applied")
    local originalName = name .. "_orig"
    assert(mod._parameters[originalName] == nil, "spectral_norm: parameter '" .. originalName .. "' already exists")
    local uName, vName = name .. "_u", name .. "_v"
    local rows, cols = matrixDims(weight.shape, dim1)
    local uVals = table.create(rows)
    for i = 1, rows do uVals[i] = math.random() * 2 - 1 end
    if not normalizeVec(uVals) then uVals[1] = 1 end
    local vVals = table.create(cols)
    for i = 1, cols do vVals[i] = math.random() * 2 - 1 end
    if not normalizeVec(vVals) then vVals[1] = 1 end
    -- Move the trainable weight to <name>_orig; buffers hold the singular vectors.
    mod._parameters[name] = nil
    rawset(mod, name, nil)
    mod:register_parameter(originalName, weight)
    mod:register_buffer(uName, C.fromFlat({ rows }, uVals, weight.dtype))
    mod:register_buffer(vName, C.fromFlat({ cols }, vVals, weight.dtype))
    local state = {
        mod = mod, name = name, originalName = originalName, uName = uName, vName = vName,
        dim1 = dim1, shape = table.clone(weight.shape), nPower = nPower, eps = epsV,
        uVals = uVals, vVals = vVals, uDtype = weight.dtype, vDtype = weight.dtype,
    }
    local function hook(m: ModuleLike, _input: RuntimeValue): RuntimeValue?
        local st = m._spectralNorm and m._spectralNorm[name]
        if st == nil then return nil end
        spectralWorking(m, st)
        return nil
    end
    state.hook = hook
    mod._spectralNorm[name] = state
    addPreHook(mod, hook)
    spectralWorking(mod, state)
    return mod
end

function M.remove_spectral_norm(mod: ModuleLike, name: string?): ModuleLike
    name = name or "weight"
    local state = mod._spectralNorm and mod._spectralNorm[name]
    assert(state ~= nil, "remove_spectral_norm: parameter '" .. tostring(name) .. "' does not have spectral_norm applied")
    local original = mod._parameters[state.originalName]
    assert(original ~= nil, "remove_spectral_norm: original parameter is missing")
    removePreHook(mod, state.hook)
    mod._spectralNorm[name] = nil
    mod._parameters[state.originalName] = nil
    rawset(mod, state.originalName, nil)
    mod._buffers[state.uName] = nil
    rawset(mod, state.uName, nil)
    mod._buffers[state.vName] = nil
    rawset(mod, state.vName, nil)
    mod._parameters[name] = original
    original._lewaTorchRole = 'parameter'
    rawset(mod, name, original)
    return mod
end

--////////////////////////////////////////////////////////////////////
-- fuse_modules (validated no-op: LewaTorch has no fused kernels)
--////////////////////////////////////////////////////////////////////

local function resolveSubmodule(mod: ModuleLike, path: string): ModuleLike?
    local cur = mod
    for part in string.gmatch(path, "[^%.]+") do
        local kids = cur._modules
        cur = if kids ~= nil then kids[part] else nil
        if cur == nil then
            return nil
        end
    end
    return cur
end

function M.fuse_modules(mod: ModuleLike, modules_to_fuse: {{string}}, inplace: boolean?, fuse_conv_bn: boolean?): ModuleLike
    assert(type(mod) == "table" and type(mod._modules) == "table", "fuse_modules: expected a Module")
    assert(type(modules_to_fuse) == "table" and #modules_to_fuse >= 1,
        "fuse_modules: modules_to_fuse must be a non-empty list of module-name lists")
    for _, group in ipairs(modules_to_fuse) do
        assert(type(group) == "table" and #group >= 1,
            "fuse_modules: each entry of modules_to_fuse must be a non-empty table of module names")
        for _, path in ipairs(group) do
            assert(type(path) == "string", "fuse_modules: module names must be strings")
            assert(resolveSubmodule(mod, path) ~= nil,
                string.format("fuse_modules: module '%s' not found", path))
        end
    end
    -- No fused kernels exist in LewaTorch: return the module unchanged after validation.
    return mod
end

function M.fuse_conv_bn_eval(conv: ModuleLike, bn: ModuleLike): ModuleLike
    assert(type(conv) == "table" and type(conv._parameters) == "table" and conv._parameters.weight ~= nil,
        "fuse_conv_bn_eval: expected a convolution module with a weight parameter")
    assert(type(bn) == "table" and type(bn._parameters) == "table" and bn._parameters.weight ~= nil,
        "fuse_conv_bn_eval: expected a batch-norm module with a weight parameter")
    -- No fused kernels exist in LewaTorch: return conv unchanged after validation.
    return conv
end

return M
