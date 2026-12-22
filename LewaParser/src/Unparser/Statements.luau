-- Unparses statement nodes and blocks to Luau source.
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Format = require(script.Parent.Format)
local Precedence = require(script.Parent.Precedence)

local Types = require(script.Parent.Parent.Types)

local StatementsUnparser = {}

local function pad(u: Types.UnparserState, level: number): string
	return Format.pad(u, level)
end

local function bindingText(u: Types.UnparserState, name: string, variable: Types.Variable?): string
	local typeNode = variable and (variable.type_ :: Types.Node?)
	if typeNode then
		return name .. ": " .. u.ops.type(u, typeNode, 0)
	end
	return name
end

-- Generic parameter list text: <T, U...> or "".
local function genericsText(generics: { Types.Node }?): string
	if not generics or #generics == 0 then
		return ""
	end
	local parts = {}
	for i = 1, #generics do
		local gen = generics[i]
		parts[i] = gen.name .. (if gen.kind == E.TypeParams.Pack then "..." else "")
	end
	return "<" .. table.concat(parts, ", ") .. ">"
end

-- Parameter list and return type text: "(a: number, ...): string".
function StatementsUnparser.signature(u: Types.UnparserState, func: Types.Node): string
	local params = {}
	local parameters = func.parameters
	for i = 1, #parameters do
		local param = parameters[i]
		local t = if param.type_ then ": " .. u.ops.type(u, param.type_, 0) else ""
		params[i] = param.name .. t
	end
	if func.vararg then
		local t = if func.vararg.type_ then ": " .. u.ops.type(u, func.vararg.type_, 0) else ""
		params[#params + 1] = "..." .. t
	end
	local text = "(" .. table.concat(params, ", ") .. ")"
	if func.returnType then
		text ..= ": " .. u.ops.type(u, func.returnType, 0)
	end
	return text
end

-- Body text for a function expression that starts at `level` indentation.
-- Returns " end" for an empty body, or "\n...\n<indent>end" for a non-empty one.
function StatementsUnparser.bodyText(u: Types.UnparserState, func: Types.Node, level: number): string
	local bodyText = u.ops.block(u, func.body, level + 1)
	if bodyText == "" then
		return " end"
	end
	return "\n" .. bodyText .. "\n" .. pad(u, level) .. "end"
end

-- Full function expression text: function<T>(...) ... end.
function StatementsUnparser.functionText(u: Types.UnparserState, func: Types.Node, level: number): string
	return "function" .. genericsText(func.generics) .. StatementsUnparser.signature(u, func) .. StatementsUnparser.bodyText(u, func, level)
end

-- Renders statements in a block, each line prefixed with indentation.
function StatementsUnparser.block(u: Types.UnparserState, blockNode: Types.Node, level: number): string
	if not blockNode or not blockNode.statements then
		return ""
	end
	local lines = {}
	local statements = blockNode.statements
	for i = 1, #statements do
		local statement = statements[i]
		if statement.kind ~= E.Statements.Error then
			local text = u.ops.stmt(u, statement, level)
			if text ~= "" then
				lines[#lines + 1] = pad(u, level) .. text
			end
		end
	end
	return table.concat(lines, "\n")
end

local function blockAfter(u: Types.UnparserState, blockNode: Types.Node, level: number): string
	local text = u.ops.block(u, blockNode, level)
	if text == "" then
		return ""
	end
	return "\n" .. text
end

local function attributesPrefix(
	u: Types.UnparserState,
	attributes: Types.Node?,
	details: { Types.AttributeDetail }?,
	level: number
): string
	if not attributes or #attributes == 0 then
		return ""
	end
	local parts = {}
	for i = 1, #attributes do
		local attr = attributes[i]
		local detail = details and details[i]
		local argText = ""
		if detail and #detail.args > 0 then
			local args = {}
			local detailArgs = detail.args
			for j = 1, #detailArgs do
				args[j] = u.ops.expr(u, detailArgs[j], 0)
			end
			argText = "(" .. table.concat(args, ", ") .. ")"
		end
		parts[#parts + 1] = "@" .. attr .. argText .. "\n" .. pad(u, level)
	end
	return table.concat(parts)
end

local function stmt(u: Types.UnparserState, node: Types.Node, level: number): string
	local previousLevel = u.level
	u.level = level
	local kind = node.kind
	local text = ""

	if kind == E.Statements.Local then
		local nameParts = {}
		local nodeNames = node.names :: { string }
		for i = 1, #nodeNames do
			local variable = (node.variables :: { Types.Variable })[i]
			nameParts[i] = bindingText(u, nodeNames[i], variable)
		end
		local names = table.concat(nameParts, ", ")
		local keyword = if node.isConst then "const" else "local"
		if node.exported then
			keyword = "export " .. keyword
		end
		if #node.values > 0 then
			local values = {}
			local nodeValues = node.values
			for i = 1, #nodeValues do
				values[i] = u.ops.expr(u, nodeValues[i], 0)
			end
			text = keyword .. " " .. names .. " = " .. table.concat(values, ", ")
		else
			text = keyword .. " " .. names
		end
	elseif kind == E.Statements.Assign then
		local targets = {}
		local nodeTargets = node.targets
		for i = 1, #nodeTargets do
			targets[i] = u.ops.expr(u, nodeTargets[i], 0)
		end
		local values = {}
		local nodeValues = node.values
		for i = 1, #nodeValues do
			values[i] = u.ops.expr(u, nodeValues[i], 0)
		end
		text = table.concat(targets, ", ") .. " = " .. table.concat(values, ", ")
	elseif kind == E.Statements.CompoundAssign then
		text = u.ops.expr(u, node.target, 0) .. " " .. (Precedence.compound[node.op] or "+=") .. " " .. u.ops.expr(u, node.value, 0)
	elseif kind == E.Statements.Function then
		local func = node.func
		text = attributesPrefix(u, node.attributes, node.attributeDetails, level)
			.. "function "
			.. node.name
			.. genericsText(func.generics)
			.. StatementsUnparser.signature(u, func)
			.. StatementsUnparser.bodyText(u, func, level)
	elseif kind == E.Statements.LocalFunction then
		local func = node.func
		local keyword = if node.isConst then "const function" else "local function"
		if node.exported then
			keyword = "export function"
		end
		text = attributesPrefix(u, node.attributes, node.attributeDetails, level)
			.. keyword
			.. " "
			.. node.name
			.. genericsText(func.generics)
			.. StatementsUnparser.signature(u, func)
			.. StatementsUnparser.bodyText(u, func, level)
	elseif kind == E.Statements.If then
		local out = { "if ", u.ops.expr(u, node.condition, 0), " then", blockAfter(u, node.thenBlock, level + 1) }
		local elseIfs = node.elseIfs
		for i = 1, #elseIfs do
			local elseIf = elseIfs[i]
			out[#out + 1] = "\n" .. pad(u, level) .. "elseif " .. u.ops.expr(u, elseIf.condition, 0) .. " then"
			out[#out + 1] = blockAfter(u, elseIf.block, level + 1)
		end
		if node.elseBlock then
			out[#out + 1] = "\n" .. pad(u, level) .. "else"
			out[#out + 1] = blockAfter(u, node.elseBlock, level + 1)
		end
		out[#out + 1] = "\n" .. pad(u, level) .. "end"
		text = table.concat(out)
	elseif kind == E.Statements.For then
		local binding = bindingText(u, node.name :: string, node.variable)
		local out = "for " .. binding .. " = " .. u.ops.expr(u, node.start, 0) .. ", " .. u.ops.expr(u, node.limit, 0)
		if node.step then
			out ..= ", " .. u.ops.expr(u, node.step, 0)
		end
		out ..= " do" .. blockAfter(u, node.body, level + 1) .. "\n" .. pad(u, level) .. "end"
		text = out
	elseif kind == E.Statements.ForIn then
		local nameParts = {}
		local nodeNames = node.names
		local nodeVariables = node.variables
		for i = 1, #nodeNames do
			local variable = nodeVariables and nodeVariables[i]
			nameParts[i] = bindingText(u, nodeNames[i], variable)
		end
		local iterators = {}
		local nodeIterators = node.iterators
		for i = 1, #nodeIterators do
			iterators[i] = u.ops.expr(u, nodeIterators[i], 0)
		end
		text = "for "
			.. table.concat(nameParts, ", ")
			.. " in "
			.. table.concat(iterators, ", ")
			.. " do"
			.. blockAfter(u, node.body, level + 1)
			.. "\n"
			.. pad(u, level)
			.. "end"
	elseif kind == E.Statements.While then
		text = "while " .. u.ops.expr(u, node.condition, 0) .. " do" .. blockAfter(u, node.body, level + 1) .. "\n" .. pad(u, level) .. "end"
	elseif kind == E.Statements.Repeat then
		text = "repeat" .. blockAfter(u, node.body, level + 1) .. "\n" .. pad(u, level) .. "until " .. u.ops.expr(u, node.condition, 0)
	elseif kind == E.Statements.Do then
		text = "do" .. blockAfter(u, node.body, level + 1) .. "\n" .. pad(u, level) .. "end"
	elseif kind == E.Statements.Return then
		if #node.values > 0 then
			local values = {}
			local nodeValues = node.values
			for i = 1, #nodeValues do
				values[i] = u.ops.expr(u, nodeValues[i], 0)
			end
			text = "return " .. table.concat(values, ", ")
		else
			text = "return"
		end
	elseif kind == E.Statements.Break then
		text = "break"
	elseif kind == E.Statements.Continue then
		text = "continue"
	elseif kind == E.Statements.ExprStatement then
		text = u.ops.expr(u, node.expression, 0)
	elseif kind == E.Statements.TypeAlias then
		local gens = node.generics
		text = (if node.exported then "export " else "")
			.. "type "
			.. node.name
			.. genericsText(gens)
			.. " = "
			.. u.ops.type(u, node.type_, 0)
	elseif kind == E.Statements.TypeFunction then
		local params = table.concat(node.parameters, ", ")
		if node.isVararg then
			params = if params == "" then "..." else params .. ", ..."
		end
		text = (if node.exported then "export " else "")
			.. "type function "
			.. node.name
			.. "("
			.. params
			.. ")"
			.. blockAfter(u, node.body, level + 1)
			.. "\n"
			.. pad(u, level)
			.. "end"
	elseif kind == E.Statements.Declare then
		if node.isFunction then
			local params = {}
			local nodeParameters = node.parameters
			for i = 1, #nodeParameters do
				local param = nodeParameters[i]
				local typeText = if param.type_ then ": " .. u.ops.type(u, param.type_, 0) else ""
				if param.kind == E.TypeParams.Variadic then
					params[i] = "..." .. typeText
				else
					params[i] = param.name .. typeText
				end
			end
			local returnText = if node.type_ then ": " .. u.ops.type(u, node.type_, 0) else ""
			text = "declare function "
				.. node.name
				.. genericsText(node.generics)
				.. "("
				.. table.concat(params, ", ")
				.. ")"
				.. returnText
		else
			text = "declare " .. node.name .. ": " .. u.ops.type(u, node.type_, 0)
		end
	end

	u.level = previousLevel
	return text
end

StatementsUnparser.stmt = stmt

return StatementsUnparser
