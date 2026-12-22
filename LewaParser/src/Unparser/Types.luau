-- Unparses type nodes to Luau source.
local Shared = require(script.Parent.Parent.Types)
local E: Shared.EnumsTable = require(script.Parent.Parent.Enums)
local Format = require(script.Parent.Format)

local TypesUnparser = {}

local function typeExpr(u: Shared.UnparserState, node: Shared.Node, minPrec: number?): string
	local kind = node.kind
	if kind == E.Types.Name then
		return node.name
	elseif kind == E.Types.StringLiteral then
		return node.raw or Format.quote(node.value)
	elseif kind == E.Types.BoolLiteral then
		return if node.value then "true" else "false"
	elseif kind == E.Types.Generic then
		local args = {}
		local arguments = node.arguments
		for i = 1, #arguments do
			args[i] = typeExpr(u, arguments[i], 0)
		end
		local text = typeExpr(u, node.base, 4) .. "<" .. table.concat(args, ", ") .. ">"
		return text
	elseif kind == E.Types.Table then
		local fields = {}
		local nodeFields = node.fields
		for i = 1, #nodeFields do
			local field = nodeFields[i]
			if field.kind == E.TypeFields.Property then
				fields[i] = field.name .. ": " .. typeExpr(u, field.type_, 0)
			elseif field.kind == E.TypeFields.Key then
				fields[i] = Format.bracket(typeExpr(u, field.key, 0)) .. ": " .. typeExpr(u, field.value, 0)
			else
				fields[i] = typeExpr(u, field.type_, 0)
			end
		end
		return "{" .. table.concat(fields, ", ") .. "}"
	elseif kind == E.Types.Function then
		local out = {}
		if node.generics then
			local gens = {}
			local generics = node.generics
			for i = 1, #generics do
				local gen = generics[i]
				gens[i] = gen.name .. (if gen.kind == E.TypeParams.Pack then "..." else "")
			end
			out[#out + 1] = "<" .. table.concat(gens, ", ") .. ">"
		end
		local params = {}
		local parameters = node.parameters
		for i = 1, #parameters do
			local param = parameters[i]
			if param.kind == E.TypeParams.Variadic then
				params[i] = "..." .. (if param.type_ then typeExpr(u, param.type_, 4) else "")
			else
				if not param.type_ then
					error("function type parameter has no type")
				end
				params[i] = (if param.name then param.name .. ": " else "") .. typeExpr(u, param.type_, 0)
			end
		end
		out[#out + 1] = "(" .. table.concat(params, ", ") .. ") -> " .. typeExpr(u, node.returns, 0)
		return table.concat(out)
	elseif kind == E.Types.Union then
		local text = typeExpr(u, node.left, 1) .. " | " .. typeExpr(u, node.right, 2)
		if minPrec > 1 then
			return "(" .. text .. ")"
		end
		return text
	elseif kind == E.Types.Intersection then
		local text = typeExpr(u, node.left, 2) .. " & " .. typeExpr(u, node.right, 3)
		if minPrec > 2 then
			return "(" .. text .. ")"
		end
		return text
	elseif kind == E.Types.Optional then
		local text = typeExpr(u, node.type_, 4) .. "?"
		if minPrec > 3 then
			return "(" .. text .. ")"
		end
		return text
	elseif kind == E.Types.Variadic then
		if node.suffix then
			return typeExpr(u, node.type_, 4) .. "..."
		end
		return "..." .. (if node.type_ then typeExpr(u, node.type_, 4) else "")
	elseif kind == E.TypeParams.Variadic then
		return "..." .. (if node.type_ then typeExpr(u, node.type_, 4) else "")
	elseif kind == E.Types.Tuple then
		local items = {}
		local nodeItems = node.items
		for i = 1, #nodeItems do
			items[i] = typeExpr(u, nodeItems[i], 0)
		end
		return "(" .. table.concat(items, ", ") .. ")"
	elseif kind == E.Types.Typeof then
		return "typeof(" .. u.ops.expr(u, node.expression, 0) .. ")"
	elseif kind == E.Types.Parentheses then
		return "(" .. typeExpr(u, node.type_, 0) .. ")"
	end
	error(`cannot unparse type kind '{tostring(node.kind)}'`)
end

TypesUnparser.typeExpr = typeExpr

return TypesUnparser
