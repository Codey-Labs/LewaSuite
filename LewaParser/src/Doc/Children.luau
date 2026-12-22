-- Ordered child fields for every node kind. Explicit order keeps walks,
-- Find results, and unparse output deterministic.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)

local specs: { [Types.Symbol]: { Types.NodeValue } } = {}

local function set(kind: Types.Symbol, list: { Types.NodeValue }): ()
	specs[kind] = list
end

-- Statements -----------------------------------------------------------------
set(E.Statements.Block, { "statements" })
set(E.Statements.Local, { "variables", "values" })
set(E.Statements.Assign, { "targets", "values" })
set(E.Statements.CompoundAssign, { "target", "value" })
set(E.Statements.Function, { "func" })
set(E.Statements.LocalFunction, { "func" })
set(E.Statements.If, { "condition", "thenBlock", { "elseIfs", { "condition", "block" } }, "elseBlock" })
set(E.Statements.For, { "variable", "start", "limit", "step", "body" })
set(E.Statements.ForIn, { "variables", "iterators", "body" })
set(E.Statements.While, { "condition", "body" })
set(E.Statements.Repeat, { "body", "condition" })
set(E.Statements.Do, { "body" })
set(E.Statements.Return, { "values" })
set(E.Statements.ExprStatement, { "expression" })
set(E.Statements.TypeAlias, { "generics", "type_" })
set(E.Statements.TypeFunction, { "body" })
set(E.Statements.Declare, { "generics", "parameters", "type_" })
set(E.Statements.Error, { "statements" })

-- Expressions ----------------------------------------------------------------
set(E.Expressions.InterpolatedString, { "segments" })
set(E.Expressions.Call, { "callee", "args" })
set(E.Expressions.Function, { "generics", "parameters", "vararg", "returnType", "body" })
set(E.Expressions.Table, { "items" })
set(E.Expressions.Binary, { "left", "right" })
set(E.Expressions.Unary, { "operand" })
set(E.Expressions.Parentheses, { "expression" })
set(E.Expressions.IfElse, { "condition", "thenValue", { "elseIfs", { "condition", "value" } }, "elseValue" })
set(E.Expressions.ConditionalBinding, { "type_", "value" })
set(E.Expressions.TypeCast, { "expression", "type_" })
set(E.Expressions.Field, { "object" })
set(E.Expressions.Index, { "object", "index" })

-- Table items ----------------------------------------------------------------
set(E.TableItems.Value, { "value" })
set(E.TableItems.NameKey, { "value" })
set(E.TableItems.Key, { "key", "value" })

-- String parts ---------------------------------------------------------------
set(E.StringParts.Expression, { "expression" })

-- Types ----------------------------------------------------------------------
set(E.Types.Generic, { "base", "arguments" })
set(E.Types.Table, { "fields" })
set(E.Types.Function, { "generics", "parameters", "returns" })
set(E.Types.Union, { "left", "right" })
set(E.Types.Intersection, { "left", "right" })
set(E.Types.Optional, { "type_" })
set(E.Types.Variadic, { "type_" })
set(E.Types.Tuple, { "items" })
set(E.Types.Typeof, { "expression" })
set(E.Types.Parentheses, { "type_" })

-- Type table fields ----------------------------------------------------------
set(E.TypeFields.Property, { "type_" })
set(E.TypeFields.Key, { "key", "value" })
set(E.TypeFields.Value, { "type_" })

-- Type parameters ------------------------------------------------------------
set(E.TypeParams.Parameter, { "type_" })
set(E.TypeParams.Variadic, { "type_" })

local Children = {}

-- Precompiled traversal operations preserve the spec order without per-node
-- type checks.
local OP_SINGLE = 1 -- one child node field
local OP_LIST = 2 -- one child node array field
local OP_ELSEIF_BLOCK = 3 -- elseIf list with condition/block
local OP_ELSEIF_VALUE = 4 -- elseIf list with condition/value
local OP_VARIABLE_TYPES = 5 -- type annotations from a variable list
local OP_VARIABLE_TYPE = 6 -- type annotation from one variable
local opTags: { [Types.Symbol]: { number } } = {}
local opFields: { [Types.Symbol]: { string } } = {}
local listFields: { [string]: boolean } = {
	statements = true,
	values = true,
	targets = true,
	iterators = true,
	generics = true,
	parameters = true,
	segments = true,
	args = true,
	items = true,
	fields = true,
	arguments = true,
}
for kind, spec in pairs(specs) do
	local tags: { number } = {}
	local fields: { string } = {}
	for i = 1, #spec do
		local entry = spec[i]
		if type(entry) == "string" then
			local field = entry :: string
			if field == "variables" then
				tags[#tags + 1] = OP_VARIABLE_TYPES
			elseif field == "variable" then
				tags[#tags + 1] = OP_VARIABLE_TYPE
			else
				tags[#tags + 1] = if listFields[field] then OP_LIST else OP_SINGLE
			end
			fields[#fields + 1] = field
		else
			local entryList = entry :: { Types.NodeValue }
			local subfields = entryList[2] :: { string }
			tags[#tags + 1] = if subfields[2] == "block" then OP_ELSEIF_BLOCK else OP_ELSEIF_VALUE
			fields[#fields + 1] = entryList[1] :: string
		end
	end
	opTags[kind] = tags
	opFields[kind] = fields
end

-- Calls fn(childNode) for each direct child in deterministic order.
function Children.forEach(node: Types.Node, fn: (child: Types.Node) -> ()): ()
	local kind = node.kind
	local tags = opTags[kind]
	if not tags then
		return
	end
	local fields = opFields[kind]
	for i = 1, #tags do
		local tag = tags[i]
		local field = fields[i]
		if tag == OP_SINGLE then
			local child = node[field]
			if child ~= nil and (child :: Types.Node).kind ~= nil then
				fn(child :: Types.Node)
			end
		elseif tag == OP_LIST then
			local list = node[field]
			if list ~= nil then
				local items = list :: { Types.Node }
				for j = 1, #items do
					local child = items[j]
					if child.kind ~= nil then
						fn(child)
					end
				end
			end
		elseif tag == OP_ELSEIF_BLOCK then
			local list = node[field]
			if list ~= nil then
				local items = list :: { Types.Node }
				for j = 1, #items do
					local item = items[j]
					local condition = item.condition
					if condition ~= nil and condition.kind ~= nil then
						fn(condition)
					end
					local block = item.block
					if block ~= nil and block.kind ~= nil then
						fn(block)
					end
				end
			end
		elseif tag == OP_ELSEIF_VALUE then
			local list = node[field]
			if list ~= nil then
				local items = list :: { Types.Node }
				for j = 1, #items do
					local item = items[j]
					local condition = item.condition
					if condition ~= nil and condition.kind ~= nil then
						fn(condition)
					end
					local value = item.value
					if value ~= nil and value.kind ~= nil then
						fn(value)
					end
				end
			end
		elseif tag == OP_VARIABLE_TYPES then
			local variables = node[field] :: { Types.Variable }?
			if variables ~= nil then
				for j = 1, #variables do
					local typeNode = variables[j].type_
					if typeNode ~= nil and typeNode.kind ~= nil then
						fn(typeNode)
					end
				end
			end
		else
			local variable = node[field] :: Types.Variable?
			if variable ~= nil and variable.type_ ~= nil and variable.type_.kind ~= nil then
				fn(variable.type_)
			end
		end
	end
end

return Children
