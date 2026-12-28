--!strict
-- LewaTorch.Func  torch.func-compatible transforms
-- grad, value_and_grad, grad_and_value, jacrev, hessian, vmap, functional_call.
-- Argument indices and argnums are 1-based (Luau convention); vmap in_dims /
-- out_dims are 1-based dims.
local Types = require(script.Parent.Types)
local C = require(script.Parent.ExtraCommon)
local AutogradAPI = require(script.Parent.AutogradAPI)
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue

export type FuncValue = number | boolean | string | Tensor | {FuncValue} | {[string]: FuncValue}
export type FuncFn = (FuncValue, ...FuncValue) -> FuncValue
export type PackedFuncArgs = { n: number, [number]: FuncValue }
export type ArgNums = number | {number}
export type GradResult = Tensor? | {Tensor?}
export type GradFn = (...FuncValue) -> GradResult
export type ValueGradFn = (...FuncValue) -> (Tensor, GradResult)
export type GradValueFn = (...FuncValue) -> (GradResult, Tensor)
export type JacobianFn = (...FuncValue) -> Tensor
export type VmapOptions = {
    in_dims: number | boolean | {number | boolean}?,
    out_dims: number?,
}
export type VmapFn = (...FuncValue) -> FuncValue
export type TensorMap = { [string]: Tensor }
export type ModuleTable = {
    _parameters: TensorMap?,
    _buffers: TensorMap?,
    _modules: { [string]: ModuleTable }?,
}
export type FunctionalModule = FuncFn | ModuleTable

local M = {}

local function pickArg(args: PackedFuncArgs, argnum: number): Tensor
    assert(type(argnum) == "number" and argnum >= 1, "func: argnums entries must be positive integers")
    local v = args[argnum]
    assert(v ~= nil, "func: argument " .. tostring(argnum) .. " is missing or nil")
    assert(C.isTensor(v), "func: differentiated argument " .. tostring(argnum) .. " must be a Tensor")
    return v :: Tensor
end

local function resolveArgNums(argnums: ArgNums?): {number}
    if argnums == nil then return { 1 } end
    if type(argnums) == "number" then return { argnums } end
    if type(argnums) == "table" then
        local list = argnums :: {number}
        assert(#list > 0, "func: argnums table must not be empty")
        return list
    end
    error("func: argnums must be a number or a table of numbers")
end

local function prepareArgs(args: PackedFuncArgs, nums: {number}): (PackedFuncArgs, {Tensor})
    local newArgs: PackedFuncArgs = { n = args.n }
    for i = 1, args.n do newArgs[i] = args[i] end
    local ins = table.create(#nums)
    for i, n in ipairs(nums) do
        local a = pickArg(args, n)
        local g: Tensor = a
        if not a.requires_grad then
            g = a:detach():clone()
            g:requires_grad_(true)
            newArgs[n] = g
        end
        ins[i] = g
    end
    return newArgs, ins
end

local function scalarize(out: FuncValue, name: string): Tensor
    assert(C.isTensor(out), name .. ": function must return a Tensor")
    local t = out :: Tensor
    if t.numel == 1 then return t end
    return t:sum()
end

function M.grad(fn: FuncFn, argnums: ArgNums?): GradFn
    assert(type(fn) == "function", "func.grad: fn must be a function")
    local asTable = type(argnums) == "table"
    return function(...: FuncValue): GradResult
        local args = table.pack(...) :: PackedFuncArgs
        local nums = resolveArgNums(argnums)
        local newArgs, ins = prepareArgs(args, nums)
        local out = scalarize(fn(table.unpack(newArgs, 1, args.n)), "func.grad")
        local g = AutogradAPI.grad(out, ins, nil, nil)
        if asTable then return g end
        return (g :: {Tensor?})[1]
    end
end

local function valueGrad(fn: FuncFn, argnums: ArgNums?): ValueGradFn
    assert(type(fn) == "function", "func: fn must be a function")
    local asTable = type(argnums) == "table"
    return function(...: FuncValue): (Tensor, GradResult)
        local args = table.pack(...) :: PackedFuncArgs
        local nums = resolveArgNums(argnums)
        local newArgs, ins = prepareArgs(args, nums)
        local outVal = fn(table.unpack(newArgs, 1, args.n))
        local seed = scalarize(outVal, "func")
        local out = outVal :: Tensor
        local g = AutogradAPI.grad(seed, ins, nil, nil)
        if asTable then return out, g end
        return out, (g :: {Tensor?})[1]
    end
end

function M.value_and_grad(fn: FuncFn, argnums: ArgNums?): ValueGradFn
    return valueGrad(fn, argnums)
end

function M.grad_and_value(fn: FuncFn, argnums: ArgNums?): GradValueFn
    local f = valueGrad(fn, argnums)
    return function(...: FuncValue): (GradResult, Tensor)
        local v, g = f(...)
        return g, v
    end
end

function M.jacrev(fn: FuncFn, argnums: ArgNums?): JacobianFn
    assert(type(fn) == "function", "func.jacrev: fn must be a function")
    return function(...: FuncValue): Tensor
        local args = table.pack(...) :: PackedFuncArgs
        local nums = resolveArgNums(argnums)
        assert(#nums == 1, "func.jacrev: only one argument can be differentiated at a time")
        local newArgs, ins = prepareArgs(args, nums)
        local x = ins[1]
        local outVal = fn(table.unpack(newArgs, 1, args.n))
        assert(C.isTensor(outVal), "func.jacrev: function must return a Tensor")
        local out = outVal :: Tensor
        local m = out.numel
        local n = x.numel
        local jacVals = table.create(m * n, 0)
        for r = 1, m do
            local seedVals = table.create(m, 0)
            seedVals[r] = 1
            local seed = C.fromFlat(out.shape, seedVals, out.dtype)
            local g = AutogradAPI.grad(out, x, seed, nil) :: Tensor
            local gv = g:to_table()
            local rowBase = (r - 1) * n
            for c = 1, n do jacVals[rowBase + c] = gv[c] end
        end
        local shape = {}
        for i = 1, #out.shape do shape[#shape + 1] = out.shape[i] end
        for i = 1, #x.shape do shape[#shape + 1] = x.shape[i] end
        return C.fromFlat(shape, jacVals, x.dtype)
    end
end

function M.hessian(fn: FuncFn, argnums: ArgNums?): JacobianFn
    assert(type(fn) == "function", "func.hessian: fn must be a function")
    return function(...: FuncValue): Tensor
        local args = table.pack(...) :: PackedFuncArgs
        local nums = resolveArgNums(argnums)
        assert(#nums == 1, "func.hessian: only one argument can be differentiated at a time")
        local newArgs, ins = prepareArgs(args, nums)
        local x = ins[1]
        local out = fn(table.unpack(newArgs, 1, args.n))
        local seedOut = scalarize(out, "func.hessian")
        local n = x.numel
        local hv = table.create(n * n, 0)
        local g = AutogradAPI.grad(seedOut, x, nil, { create_graph = true }) :: Tensor?
        if g ~= nil and g.requires_grad then
            for r = 1, n do
                local seedVals = table.create(n, 0)
                seedVals[r] = 1
                local seed = C.fromFlat(g.shape, seedVals, g.dtype)
                local row = AutogradAPI.grad(g, x, seed, nil) :: Tensor
                local rv = row:to_table()
                local base = (r - 1) * n
                for c = 1, n do hv[base + c] = rv[c] end
            end
        end
        return C.fromFlat({ n, n }, hv, x.dtype)
    end
end

local function stackSlices(slices: {FuncValue}, outDims: number, B: number, name: string): Tensor
    local firstVal = slices[1]
    assert(C.isTensor(firstVal), name .. ": function must return Tensors")
    local first = firstVal :: Tensor
    local shape = first.shape
    local nd = #shape
    local od = outDims
    if od < 0 then od = nd + 2 + od end
    assert(od >= 1 and od <= nd + 1, name .. ": out_dims out of range")
    for i = 2, B do
        local sVal = slices[i]
        assert(C.isTensor(sVal), name .. ": vmap outputs must have matching shapes")
        local s = sVal :: Tensor
        assert(#s.shape == nd, name .. ": vmap outputs must have matching shapes")
        for d = 1, nd do
            assert(s.shape[d] == shape[d], name .. ": vmap outputs must have matching shapes")
        end
        assert(s.dtype == first.dtype, name .. ": mixed dtypes " .. tostring(first.dtype) .. " and " .. tostring(s.dtype) .. "; cast inputs to one dtype first")
    end
    local outShape = table.create(nd + 1)
    for i = 1, od - 1 do outShape[i] = shape[i] end
    outShape[od] = B
    for i = od, nd do outShape[i + 1] = shape[i] end
    local stIn = table.create(nd)
    local acc = 1
    for d = nd, 1, -1 do
        stIn[d] = acc
        acc *= shape[d]
    end
    local st = table.create(nd + 1)
    local acc2 = 1
    for d = nd + 1, 1, -1 do
        st[d] = acc2
        acc2 *= outShape[d]
    end
    local vals = table.create(acc2, 0)
    for bi = 1, B do
        local sv = (slices[bi] :: Tensor):to_table()
        for li = 0, #sv - 1 do
            local rem = li
            local outOff = (bi - 1) * st[od]
            for d = 1, nd do
                local c = math.floor(rem / stIn[d])
                rem -= c * stIn[d]
                local outD = if d < od then d else d + 1
                outOff += c * st[outD]
            end
            vals[outOff + 1] = sv[li + 1]
        end
    end
    return C.fromFlat(outShape, vals, first.dtype)
end

function M.vmap(fn: FuncFn, opts: VmapOptions?): VmapFn
    assert(type(fn) == "function", "func.vmap: fn must be a function")
    local o: VmapOptions = opts or {}
    assert(type(o) == "table", "func.vmap: opts must be a table")
    return function(...: FuncValue): FuncValue
        local args = table.pack(...) :: PackedFuncArgs
        local inDims = o.in_dims
        local outDims = if o.out_dims == nil then 1 else o.out_dims
        local batchSize: number? = nil
        local dimsPerArg: { [number]: number? } = {}
        for i = 1, args.n do
            local a = args[i]
            local d: number | boolean? = nil
            if type(inDims) == "table" then
                d = (inDims :: {number | boolean})[i]
            else
                d = inDims
            end
            if C.isTensor(a) and d ~= nil and d ~= false then
                local aT = a :: Tensor
                assert(type(d) == "number", "func.vmap: in_dims entries must be numbers, nil or false")
                local dimArg = d :: number
                local dim = if dimArg < 0 then dimArg + aT.ndim + 1 else dimArg
                assert(dim >= 1 and dim <= aT.ndim and dim % 1 == 0,
                    "func.vmap: in_dims out of range for argument " .. i)
                dimsPerArg[i] = dim
                local bs = aT.shape[dim]
                if batchSize == nil then
                    batchSize = bs
                else
                    assert(batchSize == bs, "func.vmap: all batched arguments must share the batch size")
                end
            else
                dimsPerArg[i] = nil
            end
        end
        local B = batchSize
        assert(B ~= nil and B >= 1, "func.vmap: at least one argument must be batched")
        local batch = B :: number
        local slicesOut: {FuncValue} = table.create(batch)
        for bi = 1, batch do
            local callArgs: { [number]: FuncValue } = {}
            for i = 1, args.n do
                local a = args[i]
                local dim = dimsPerArg[i]
                if dim ~= nil then callArgs[i] = (a :: Tensor):select(dim, bi) else callArgs[i] = a end
            end
            slicesOut[bi] = fn(table.unpack(callArgs, 1, args.n))
        end
        local firstOut = slicesOut[1]
        if C.isTensor(firstOut) then
            return stackSlices(slicesOut, outDims, batch, "func.vmap")
        end
        assert(type(firstOut) == "table", "func.vmap: function must return a Tensor or a table of Tensors")
        local firstTable = firstOut :: { [string]: FuncValue }
        local result: { [string]: FuncValue } = {}
        for key, v in pairs(firstTable) do
            if C.isTensor(v) then
                local list: {FuncValue} = table.create(batch)
                for bi = 1, batch do
                    local itemVal = slicesOut[bi]
                    assert(type(itemVal) == "table", "func.vmap: output structure must match across the batch")
                    local item = itemVal :: { [string]: FuncValue }
                    assert(C.isTensor(item[key]), "func.vmap: output structure must match across the batch")
                    list[bi] = item[key]
                end
                result[key] = stackSlices(list, outDims, batch, "func.vmap")
            else
                result[key] = v
            end
        end
        return result
    end
end

function M.functional_call(module: FunctionalModule, params: TensorMap, ...: FuncValue): FuncValue
    assert(type(module) == "table" or type(module) == "function",
        "func.functional_call: module must be a Module or function")
    assert(type(params) == "table", "func.functional_call: parameters must be a table")
    local undo: { { tbl: TensorMap, key: string, old: Tensor } } = {}
    if type(module) == "table" then
        local mod = module :: ModuleTable
        local function findTarget(name: string): (TensorMap?, string?)
            if mod._parameters ~= nil and mod._parameters[name] ~= nil then return mod._parameters, name end
            if mod._buffers ~= nil and mod._buffers[name] ~= nil then return mod._buffers, name end
            local cur = mod
            local parts: {string} = {}
            for part in string.gmatch(name, "[^%.]+") do parts[#parts + 1] = part end
            for i = 1, #parts - 1 do
                local modules = cur._modules
                if modules == nil then return nil, nil end
                local nextModule = modules[parts[i]]
                if nextModule == nil then return nil, nil end
                cur = nextModule
            end
            local leaf = parts[#parts]
            if leaf == nil then return nil, nil end
            if cur._parameters ~= nil and cur._parameters[leaf] ~= nil then return cur._parameters, leaf end
            if cur._buffers ~= nil and cur._buffers[leaf] ~= nil then return cur._buffers, leaf end
            return nil, nil
        end
        for name, val in pairs(params) do
            local tbl, key = findTarget(tostring(name))
            assert(tbl ~= nil and key ~= nil,
                "func.functional_call: '" .. tostring(name) .. "' is not a parameter or buffer of the module")
            local targetTbl = tbl :: TensorMap
            local targetKey = key :: string
            undo[#undo + 1] = { tbl = targetTbl, key = targetKey, old = targetTbl[targetKey] }
            targetTbl[targetKey] = val
        end
    end
    local args = table.pack(...) :: PackedFuncArgs
    local ok, res = pcall(function()
        local fn = module :: FuncFn
        return fn(table.unpack(args, 1, args.n))
    end)
    for i = #undo, 1, -1 do
        local entry = undo[i]
        entry.tbl[entry.key] = entry.old
    end
    if not ok then error(res, 0) end
    return res :: FuncValue
end

return M
