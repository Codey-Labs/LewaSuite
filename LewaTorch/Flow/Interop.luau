--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Flow.Interop  Tensor <-> FlowTensor<T> bridge (single source)
--
-- DelegateMethod powers the FlowTensor __index fallback: any Tensor
-- method runs on numeric projections and returns FlowTensor<T> nodes
-- with numeric-replay forwards for finite-diff backward. WrapModule
-- applies the same treatment to every function in a module table
-- (NN.Functional + new NN homes): FlowTensor args unwrap, Tensor
-- results rewrap, everything else passes through untouched, so
-- non-flow callers observe zero behavior change.
-- Plain Tensor args are allowed as constants (no grad); requires are
-- Tensor + Types only, so nothing here can cycle back into callers.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Interop = {}

-- One runtime Flow has one custom element type T; the bridge erases T as Elem.
type Elem = Types.RuntimeValue
type Flow = Types.FlowInstance<Elem>
type FT = Types.FlowTensor<Elem>
type FTNode = FT & { _flow: Flow }
type FTModule = { [string]: Elem }
type TensorLike = { shape: Types.Shape, numel: number, to_table: (self: TensorLike) -> {number} }
type Replay = (E: {{Elem}}) -> {Elem}
type PlanNode = {
    kind: string,
    idx: number?,
    value: Elem?,
    items: {[Elem]: PlanNode}?,
}
type PackedArgs = { n: number, [number]: Elem }
type VariadicFn = (...Elem) -> ...Elem

local wrappedFns: {[Elem]: boolean} = {}

local function isFT(FTlib: FTModule, v: Elem): boolean
    return typeof(v) == "table" and getmetatable(v) == FTlib
end

local function projNums(cfg: Types.FlowConfig<Elem>, elems: {Elem}): {number}
    local out: {number} = table.create(#elems)
    for i = 1, #elems do
        local v = cfg.elementToNumber(elems[i])
        assert(typeof(v) == "number", "FlowTensor interop needs numeric values")
        out[i] = v
    end
    return out
end

local function contigStrides(shape: Types.Shape): {number}
    local s: {number} = {}
    local acc = 1
    for d = #shape, 1, -1 do s[d] = acc; acc *= shape[d] end
    return s
end

local function decode(li: number, shape: Types.Shape, strides: {number}): {number}
    local idx: {number} = table.create(#shape, 1)
    local r = li
    for d = 1, #shape do
        local c = math.floor(r / strides[d])
        r -= c * strides[d]
        idx[d] = c + 1
    end
    return idx
end

local function buildNumeric(_cfg: Types.FlowConfig<Elem>, shape: Types.Shape, nums: {number}): Types.Tensor
    local t = Tensor.new(shape)
    local st = contigStrides(shape)
    for li = 0, #nums - 1 do t:set_(decode(li, shape, st), nums[li + 1]) end
    return t
end

local function constructElems(cfg: Types.FlowConfig<Elem>, nums: {number}): {Elem}
    -- Numbers go through elementConstructor; wide values pass through
    -- raw (projection-exact, differentiable only over numbers).
    local out: {Elem} = table.create(#nums)
    for i = 1, #nums do
        local v: Elem = nums[i]
        out[i] = if typeof(v) == "number" then cfg.elementConstructor(v) else v
    end
    return out
end

local function isTensorLike(v: Elem): boolean
    if typeof(v) ~= "table" then return false end
    local t = v :: TensorLike
    return t.shape ~= nil and t.numel ~= nil and typeof(t.to_table) == "function"
end

-- Recursive plan node: {kind="parent", idx} | {kind="const", value} |
-- {kind="array", items}. Parents collect in discovery order, so nested
-- tensor arrays (cat lists, sequences) unwrap element-wise.
local function planValue(FTlib: FTModule, op: string, v: Elem, parents: {FTNode}, flowBox: {value: Flow?}): PlanNode
    if isFT(FTlib, v) then
        local fnode = v :: FTNode
        if flowBox.value == nil then
            flowBox.value = fnode._flow
        elseif fnode._flow ~= flowBox.value then
            error("FlowTensor: flow mismatch in " .. op)
        end
        table.insert(parents, fnode)
        return {kind = "parent", idx = #parents}
    elseif isTensorLike(v) then
        return {kind = "const", value = v}
    elseif typeof(v) == "table" then
        local items: {[Elem]: PlanNode} = {}
        local anyChild = false
        for k, e in pairs(v :: {[Elem]: Elem}) do
            items[k] = planValue(FTlib, op, e, parents, flowBox)
            anyChild = true
        end
        if not anyChild then return {kind = "const", value = v} end
        return {kind = "array", items = items}
    else
        return {kind = "const", value = v}
    end
end

local function applyPlan(node: PlanNode, E: {{Elem}}?, parents: {FTNode}, cfg: Types.FlowConfig<Elem>, live: boolean): Elem
    if node.kind == "parent" then
        local p = parents[node.idx :: number] :: FTNode
        if live then return p.tensor end
        local Esure = E :: {{Elem}}
        return buildNumeric(cfg, p.shape, projNums(cfg, Esure[node.idx :: number]))
    elseif node.kind == "const" then
        return node.value
    else
        local out: {[Elem]: Elem} = {}
        local items = node.items :: {[Elem]: PlanNode}
        for k, sub in pairs(items) do out[k] = applyPlan(sub, E, parents, cfg, live) end
        return out
    end
end

local function runWithFlow(
    FTlib: FTModule,
    flow: Flow,
    op: string,
    parents: {FTNode},
    plan: {PlanNode},
    n: number,
    selfShape: Types.Shape?,
    work: (getSelf: () -> Types.Tensor, targs: {Elem}) -> ({Elem}, number)
): ({Elem}, number)
    local cfg = flow.config
    local targs: {Elem} = {}
    for i = 1, n do targs[i] = applyPlan(plan[i], nil, parents, cfg, true) end
    local function eagerSelf(): Types.Tensor
        return (parents[1] :: FTNode).tensor
    end
    local results, rn = work(eagerSelf, targs)
    local fwdFor = function(sel: number): Replay
        return function(E: {{Elem}}): {Elem}
            local rt: {Elem} = {}
            for i = 1, n do rt[i] = applyPlan(plan[i], E, parents, cfg, false) end
            local function replaySelf(): Types.Tensor
                assert(selfShape ~= nil, "FlowTensor interop: replay without receiver shape")
                return buildNumeric(cfg, selfShape :: Types.Shape, projNums(cfg, E[1]))
            end
            local rr = work(replaySelf, rt)
            local chosen = rr[sel]
            assert(isTensorLike(chosen), "FlowTensor interop: replay shape changed")
            local chosenTensor = chosen :: TensorLike
            return constructElems(cfg, projNums(cfg, chosenTensor:to_table()))
        end
    end
    local out: {Elem} = {}
    for i = 1, rn do
        local r = results[i]
        if isFT(FTlib, r) then
            out[i] = r
        elseif typeof(r) == "table" and (r :: TensorLike).shape ~= nil and typeof((r :: TensorLike).to_table) == "function" then
            local t = r :: Types.Tensor
            local elems = constructElems(cfg, projNums(cfg, t:to_table()))
            out[i] = (FTlib.spawn :: (Flow, string, {FTNode}, Types.Tensor, {Elem}, string, Replay?) -> FT)(flow, op, parents, t, elems, "general", fwdFor(i))
        elseif typeof(r) == "table" then
            -- one level of tensor arrays; anything else passes through raw
            local allT = true
            local mapped: {Elem} = {}
            for j, e in ipairs(r :: {Elem}) do
                if typeof(e) == "table" and (e :: TensorLike).shape ~= nil and typeof((e :: TensorLike).to_table) == "function" then
                    local t = e :: Types.Tensor
                    local elems = constructElems(cfg, projNums(cfg, t:to_table()))
                    mapped[j] = (FTlib.spawn :: (Flow, string, {FTNode}, Types.Tensor, {Elem}, string, Replay?) -> FT)(flow, op, parents, t, elems, "general", fwdFor(i))
                else
                    allT = false
                    break
                end
            end
            out[i] = if allT then mapped else r
        else
            out[i] = r
        end
    end
    return out, rn
end

function Interop.DelegateMethod(FTlib: FTModule, self: FTNode, key: string, packedArgs: PackedArgs): Elem
    local flow = self._flow
    local n: number = packedArgs.n or #packedArgs
    local parents: {FTNode} = {self}
    local plan: {PlanNode} = {}
    local flowBox: {value: Flow?} = {value = flow}
    for i = 1, n do plan[i] = planValue(FTlib, key, packedArgs[i], parents, flowBox) end
    local m: Elem = (self.tensor :: Elem)[key]
    assert(typeof(m) == "function", "FlowTensor has no method " .. tostring(key))
    local method = m :: (Types.Tensor, ...Elem) -> Elem
    local out = runWithFlow(FTlib, flow, key, parents, plan, n, self.shape, function(getSelf: () -> Types.Tensor, targs: {Elem}): ({Elem}, number)
        return {method(getSelf(), table.unpack(targs, 1, n))}, 1
    end)
    return out[1]
end

function Interop.WrapFunction(F: {[string]: Elem}, key: string, FTlib: FTModule): Elem
    local fn = F[key]
    assert(typeof(fn) == "function", "WrapFunction needs a function at " .. tostring(key))
    if wrappedFns[fn] then return fn end
    local name = key
    local w = function(...: Elem): ...Elem
        local n = select("#", ...)
        local args: PackedArgs = table.pack(...)
        local flowBox: {value: Flow?} = {}
        local parents: {FTNode} = {}
        local plan: {PlanNode} = {}
        for i = 1, n do plan[i] = planValue(FTlib, name, args[i], parents, flowBox) end
        if #parents == 0 then return (fn :: VariadicFn)(table.unpack(args, 1, n)) end
        local flow = flowBox.value :: Flow
        local out, rn = runWithFlow(FTlib, flow, name, parents, plan, n, nil, function(_: () -> Types.Tensor, targs: {Elem}): ({Elem}, number)
            local rr = table.pack((fn :: VariadicFn)(table.unpack(targs, 1, n)))
            local flat: {Elem} = {}
            for i = 1, rr.n do flat[i] = rr[i] end
            return flat, rr.n
        end)
        return table.unpack(out, 1, rn)
    end
    wrappedFns[fn] = true
    wrappedFns[w] = true
    F[key] = w
    return w
end

function Interop.WrapModule(F: {[string]: Elem}, FTlib: FTModule)
    local names: {string} = {}
    for k, v in pairs(F) do
        if typeof(v) == "function" then table.insert(names, k) end
    end
    for _, k in ipairs(names) do
        Interop.WrapFunction(F, k, FTlib)
    end
end

return Interop
