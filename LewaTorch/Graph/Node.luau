--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Graph.Node
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type GraphNode = Types.GraphNode
local Node = {}
function Node.new(id: number, op: Types.Operation, inputs: {number}, outputs: {number}): GraphNode
    return {id=id, operation=op, inputs=inputs, outputs=outputs}
end
return Node
