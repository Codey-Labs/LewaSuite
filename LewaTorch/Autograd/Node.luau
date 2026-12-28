--!strict
--////////////////////////////////////////////////////////////////////
-- Autograd.Node
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Node = {}
Node.__index = Node
local _id = 0
function Node.new(op: string, parents: {Types.Tensor}, backward: (Types.Tensor, Types.Tensor) -> {Types.Tensor?}): Types.AutogradNode
    _id += 1
    return setmetatable({
        id = _id,
        op = op,
        parents = parents,
        backward = backward,
        saved = {},
    }, Node)
end
return Node
