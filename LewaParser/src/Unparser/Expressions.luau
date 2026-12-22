-- Unparses expression nodes to Luau source with correct parenthesization.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Format = require(script.Parent.Format)
local Precedence = require(script.Parent.Precedence)

local ExpressionsUnparser = {}

local function expr(u: Types.UnparserState, node: Types.Node, minPrec: number?): string
	minPrec = minPrec or 0
	local kind = node.kind

	if kind == E.Expressions.Integer then
		if node.raw then
			return node.raw
		end
		local low = node.low or 0
		local high = node.high or 0
		return tostring(high * 4294967296 + low) .. "i"
	elseif kind == E.Expressions.Number then
		return node.raw or tostring(node.value)
	elseif kind == E.Expressions.String then
		return node.raw or Format.quote(node.value)
	elseif kind == E.Expressions.Bool then
		return if node.value then "true" else "false"
	elseif kind == E.Expressions.Nil then
		return "nil"
	elseif kind == E.Expressions.Local or kind == E.Expressions.Global then
		return node.name
	elseif kind == E.Expressions.Varargs then
		return "..."
	elseif kind == E.Expressions.InterpolatedString then
		local parts = { "`" }
		local segments = node.segments
		for i = 1, #segments do
			local segment = segments[i]
			if segment.kind == E.StringParts.Text then
				parts[#parts + 1] = segment.raw or Format.interpText(segment.value)
			else
				parts[#parts + 1] = "{" .. expr(u, segment.expression, 0) .. "}"
			end
		end
		parts[#parts + 1] = "`"
		return table.concat(parts)
	elseif kind == E.Expressions.Parentheses then
		return "(" .. expr(u, node.expression, 0) .. ")"
	elseif kind == E.Expressions.Table then
		local items = {}
		local nodeItems = node.items
		for i = 1, #nodeItems do
			local item = nodeItems[i]
			if item.kind == E.TableItems.NameKey then
				items[i] = item.name .. " = " .. expr(u, item.value, 0)
			elseif item.kind == E.TableItems.Key then
				items[i] = Format.bracket(expr(u, item.key, 0)) .. " = " .. expr(u, item.value, 0)
			else
				items[i] = expr(u, item.value, 0)
			end
		end
		local text = "{" .. table.concat(items, ", ") .. "}"
		if minPrec > Precedence.primaryPrec then
			return "(" .. text .. ")"
		end
		return text
	elseif kind == E.Expressions.Binary then
		local info = Precedence.binary[node.op]
		if not info then
			return "nil"
		end
		local prec = info.prec
		local leftMin = if info.rightAssoc then prec + 1 else prec
		local rightMin = if info.rightAssoc then prec else prec + 1
		local text = expr(u, node.left, leftMin) .. " " .. info.text .. " " .. expr(u, node.right, rightMin)
		if prec < minPrec then
			return "(" .. text .. ")"
		end
		return text
	elseif kind == E.Expressions.Unary then
		local opText = Precedence.unaryText[node.op]
		if not opText then
			return "nil"
		end
		local operand = expr(u, node.operand, Precedence.unaryPrec)
		if node.op == E.UnaryOps.Negate and (string.sub(operand, 1, 1) == "-") then
			operand = "(" .. operand .. ")"
		end
		local text = opText .. operand
		if Precedence.unaryPrec < minPrec then
			return "(" .. text .. ")"
		end
		return text
	elseif kind == E.Expressions.TypeCast then
		local text = expr(u, node.expression, Precedence.castPrec) .. " :: " .. u.ops.type(u, node.type_, 0)
		if Precedence.castPrec < minPrec then
			return "(" .. text .. ")"
		end
		return text
	elseif kind == E.Expressions.Field then
		return expr(u, node.object, Precedence.primaryPrec) .. "." .. node.name
	elseif kind == E.Expressions.Index then
		return expr(u, node.object, Precedence.primaryPrec) .. Format.bracket(expr(u, node.index, 0))
	elseif kind == E.Expressions.Call then
		local args = {}
		local nodeArgs = node.args
		for i = 1, #nodeArgs do
			args[i] = expr(u, nodeArgs[i], 0)
		end
		local argText = "(" .. table.concat(args, ", ") .. ")"
		if node.method then
			return expr(u, node.callee, Precedence.primaryPrec) .. ":" .. node.method .. argText
		end
		return expr(u, node.callee, Precedence.primaryPrec) .. argText
	elseif kind == E.Expressions.Function then
		local text = u.ops.functionText(u, node, u.level or 0)
		if minPrec > 0 then
			return "(" .. text .. ")"
		end
		return text
	elseif kind == E.Expressions.IfElse then
		local parts = { "if ", expr(u, node.condition, 0), " then ", expr(u, node.thenValue, 0) }
		local elseIfs = node.elseIfs
		for i = 1, #elseIfs do
			local elseIf = elseIfs[i]
			parts[#parts + 1] = " elseif "
			parts[#parts + 1] = expr(u, elseIf.condition, 0)
			parts[#parts + 1] = " then "
			parts[#parts + 1] = expr(u, elseIf.value, 0)
		end
		parts[#parts + 1] = " else "
		parts[#parts + 1] = expr(u, node.elseValue, 0)
		local text = table.concat(parts)
		if minPrec > 0 then
			return "(" .. text .. ")"
		end
		return text
	elseif kind == E.Expressions.ConditionalBinding then
		local keyword = if node.isConst then "const" else "local"
		local typeText = if node.type_ then ": " .. u.ops.type(u, node.type_, 0) else ""
		return keyword .. " " .. node.name .. typeText .. " = " .. expr(u, node.value, 0)
	elseif kind == E.Expressions.Error then
		return "nil"
	end
	return "nil"
end

ExpressionsUnparser.expr = expr

return ExpressionsUnparser
