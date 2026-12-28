--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Graph.Builder  single IR builder
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
type Graph = Types.Graph
type GraphIR = Types.GraphIR
local IR = require(script.Parent.IR)
type BuilderState = { ir: GraphIR, nextId: number, closures: Types.ClosureMap }

local Builder = {}
Builder.__index = Builder
function Builder.new(): BuilderState
    local self = setmetatable({ir=IR.new(), nextId=1, closures={}}, Builder)
    return self
end
-- Closure stash for Tensor-side replay adapters (map/map2/sum_expr):
-- node id -> {kind, fn, ...}. Collected by Capture, consumed by Lowering.
function Builder:StashClosure(id: number, payload: Types.ClosurePayload)
    (self :: BuilderState).closures[id] = payload
end
local function resolveDType(dtype: Types.DTypeSpec?, context: string): Types.DType?
    if dtype == nil then return nil end
    return DTypeDescriptor.Resolve(dtype, context)
end
function Builder:AddInput(name: string, shape: Types.Shape?, dtype: Types.DType?): number
    local dt = resolveDType(dtype, "Graph.Builder:AddInput")
    local id = self.nextId; self.nextId+=1
    table.insert(self.ir.graph.inputs, {id=id, name=name, shape=shape, dtype=dt})
    self.ir.values[id]={id=id, shape=shape, dtype=dt}
    return id
end
function Builder:AddNode(op: Types.Operation, inputs: {number}, shape: Types.Shape?, dtype: Types.DType?, params: {[string]: number | boolean | string | {number}}?): number
    local dt = resolveDType(dtype, "Graph.Builder:AddNode")
    local outId = self.nextId; self.nextId+=1
    local node = {id=outId, operation=op, inputs=inputs, outputs={outId}, params=params}
    table.insert(self.ir.graph.nodes, node)
    self.ir.values[outId]={id=outId, shape=shape, dtype=dt}
    return outId
end
function Builder:AddConstant(t: Types.Tensor): number
local id = self.nextId; self.nextId+=1
self.ir.values[id] = {id = id, shape = t.shape, dtype = t.dtype, constant = true, tensor = t}
return id
end
function Builder:AddOutput(id: number)
    table.insert(self.ir.graph.outputs, {id=id})
end
function Builder:Build(): GraphIR
    return self.ir
end
return Builder
