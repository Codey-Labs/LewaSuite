-- Depth-first pre-order walk over the syntax tree.
local Types = require(script.Parent.Parent.Types)
local Children = require(script.Parent.Children)

local Walk = {}

function Walk.walk(root: Types.Node, visitor: Types.Visitor): ()
	local currentNode: Types.Node = root
	local currentDepth = 0
	local visit: (Types.Node, Types.Node?, number) -> ()
	local function visitChild(child: Types.Node): ()
		visit(child, currentNode, currentDepth + 1)
	end
	visit = function(node: Types.Node, parent: Types.Node?, depth: number): ()
		visitor(node, parent, depth)
		local previousNode = currentNode
		local previousDepth = currentDepth
		currentNode = node
		currentDepth = depth
		Children.forEach(node, visitChild)
		currentNode = previousNode
		currentDepth = previousDepth
	end
	visit(root, nil, 0)
end

return Walk
