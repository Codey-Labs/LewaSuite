-- Lists all call expressions in source order.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Walk = require(script.Parent.Parent.Doc.Walk)

local Calls = {}

function Calls.list(doc: Types.DocLike): { Types.Node }
	local result: { Types.Node } = {}
	Walk.walk(doc.root, function(node: Types.Node)
		if node.kind == E.Expressions.Call then
			result[#result + 1] = node
		end
	end)
	return result
end

local function exprName(expr: Types.Node?): string?
	if not expr then
		return nil
	end
	local kind = expr.kind
	if kind == E.Expressions.Global or kind == E.Expressions.Local then
		return expr.name :: string
	elseif kind == E.Expressions.Field then
		local name = expr.name :: string
		local base = exprName(expr.object :: Types.Node)
		return if base then base .. "." .. name else name
	elseif kind == E.Expressions.Index then
		local base = exprName(expr.object :: Types.Node)
		local index = expr.index :: Types.Node
		if base and index.kind == E.Expressions.String then
			return base .. "." .. (index.value :: string)
		end
		return base
	elseif kind == E.Expressions.Parentheses then
		return exprName(expr.expression :: Types.Node)
	elseif kind == E.Expressions.Call then
		return Calls.calleeName(expr)
	end
	return nil
end

-- Readable callee name for a call: "print", "obj.method", "obj:method".
function Calls.calleeName(node: Types.Node): string?
	local base = exprName(node.callee)
	if node.method then
		return if base then base .. ":" .. node.method else node.method
	end
	return base
end

return Calls
