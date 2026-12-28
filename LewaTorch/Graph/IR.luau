--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Graph.IR  single authoritative IR
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Graph = Types.Graph
type GraphIR = Types.GraphIR
type GraphValue = Types.GraphValue
local IR = {}
function IR.new(): GraphIR
    return {
        graph = {inputs={}, nodes={}, outputs={}},
        values = {},
    }
end
function IR.AddValue(ir: GraphIR, id: number, value: GraphValue)
    ir.values[id]=value
end
function IR.GetValue(ir: GraphIR, id: number): GraphValue?
    return ir.values[id]
end
return IR
