--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Graph.Compiled  user-facing compiled graphs (LewaTorch.Graph)
--
-- Wraps a plain function of Tensors. Each execute() with a new input
-- shape/dtype signature captures + compiles once and caches; repeat
-- signatures replay the cached artifact with no recompile. Callable via
-- :execute(...) or directly (...) through __call. Replay always goes
-- through the same Operations/Kernels as eager (fused where possible).
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Capture = require(script.Parent.Capture)
local Compiler = require(script.Parent.Parent.Compiler.Compiler)
local FlowTensorLib = require(script.Parent.Parent.Flow.FlowTensor)
type CompiledState = Types.CompiledGraph & {
    _fn: (...Types.Tensor) -> Types.RuntimeValue,
    _cache: { [string]: Types.CompiledKernel },
}

local Compiled = {}
Compiled.__index = Compiled
local function sigOf(args: {Types.Tensor}): string
    local parts: {string} = {}
    for _, a in ipairs(args) do
        table.insert(parts, table.concat(a.shape, "x") .. ":" .. tostring(a.dtype))
    end
    return table.concat(parts, ";")
end
function Compiled:execute(...: Types.Tensor): Types.Tensor
    local state = self :: CompiledState
    local args: {Types.Tensor} = {...}
    assert(#args >= 1, "compiled graph needs input tensors")
    for i, a in ipairs(args) do
        assert(typeof(a) == "table" and (a :: Types.Tensor).shape ~= nil, "compiled graph execute needs Tensors (arg " .. i .. ")")
        if getmetatable(a) == FlowTensorLib then
            error("LewaTorch.Graph does not support FlowTensor inputs yet (use Tensor inputs)")
        end
    end
    local key = sigOf(args)
    local hit = state._cache[key]
    if hit ~= nil then
        return (hit :: Types.CompiledKernel):execute(table.unpack(args))
    end
    local ir, closures = Capture.Capture(state._fn, args)
    local ck = Compiler.Compile(ir, nil, closures)
    state._cache[key] = ck
    return ck:execute(table.unpack(args))
end
function Compiled:cacheSize(): number
    local n = 0
    for _ in pairs((self :: CompiledState)._cache) do n += 1 end
    return n
end
function Compiled:clear()
    (self :: CompiledState)._cache = {}
end
local Meta = {
    __index = Compiled,
    __call = function(self: CompiledState, ...: Types.Tensor): Types.Tensor
        return self:execute(...)
    end,
}
local function New(fn: (...Types.Tensor) -> Types.RuntimeValue): Types.CompiledGraph
    local state: CompiledState = setmetatable({ _fn = fn, _cache = {} }, Meta) :: CompiledState
    return state
end
return {New = New}