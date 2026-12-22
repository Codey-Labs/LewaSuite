-- Builds node -> parent lookup on first use.
local Types = require(script.Parent.Parent.Types)
local Children = require(script.Parent.Children)

local ParentMap = {}

function ParentMap.build(root: Types.Node): { [Types.Node]: Types.Node }
	local map = {}
	local function visit(node)
		Children.forEach(node, function(child)
			map[child] = node
			visit(child)
		end)
	end
	visit(root)
	return map
end

return ParentMap
