-- Lists all function expressions in source order, including named ones.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Walk = require(script.Parent.Parent.Doc.Walk)

local Functions = {}

function Functions.list(doc: Types.DocLike): { Types.Node }
	local result = {}
	Walk.walk(doc.root, function(node)
		if node.kind == E.Expressions.Function then
			result[#result + 1] = node
		end
	end)
	return result
end

return Functions
