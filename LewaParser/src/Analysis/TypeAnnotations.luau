-- Extracts explicit type annotations in source order. With inferTypes = true,
-- also adds inferred records for unannotated variables, returns, and expressions.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Walk = require(script.Parent.Parent.Doc.Walk)

local TypeAnnotations = {}

local function add(
	list: { Types.TypeAnnotation },
	kind: Types.Symbol,
	owner: Types.Node,
	name: string?,
	typeNode: Types.Node?,
	variable: Types.Variable?,
	doc: Types.DocLike
): ()
	if typeNode == nil then
		return
	end
	list[#list + 1] = {
		kind = kind,
		name = name,
		type_ = typeNode,
		text = doc:Text(typeNode),
		variable = variable,
		owner = owner,
		inferred = false,
	}
end

local function addVariable(
	list: { Types.TypeAnnotation },
	variable: Types.Variable,
	owner: Types.Node,
	doc: Types.DocLike
): ()
	local typeNode = variable.type_
	if typeNode == nil then
		return
	end
	local kind = E.TypeAnnotationKinds.Local
	if variable.kind == E.VariableKinds.Parameter then
		kind = E.TypeAnnotationKinds.Parameter
	elseif variable.kind == E.VariableKinds.LoopVariable then
		kind = E.TypeAnnotationKinds.LoopVariable
	elseif variable.kind == E.VariableKinds.Const then
		kind = E.TypeAnnotationKinds.Const
	end
	add(list, kind, owner, variable.name, typeNode, variable, doc)
end

local function addParameters(
	list: { Types.TypeAnnotation },
	parameters: { Types.Node }?,
	owner: Types.Node,
	doc: Types.DocLike
): ()
	if parameters == nil then
		return
	end
	for i = 1, #parameters do
		local param = parameters[i]
		local kind = if param.kind == E.TypeParams.Variadic
			then E.TypeAnnotationKinds.Vararg
			else E.TypeAnnotationKinds.Parameter
		add(list, kind, owner, param.name, param.type_, param.variable, doc)
	end
end

local function annotationSortKey(item: Types.TypeAnnotation): (number, number)
	local position: number
	if not item.inferred then
		position = item.type_.startIndex
	elseif item.kind == E.TypeAnnotationKinds.Return and item.owner.body then
		position = item.owner.body.startIndex
	elseif item.variable ~= nil and item.variable.nameRange ~= nil then
		position = item.variable.nameRange[1]
	else
		position = item.owner.startIndex
	end
	local priority: number
	if not item.inferred then
		priority = 0
	elseif item.kind == E.TypeAnnotationKinds.Return then
		priority = 1
	elseif item.kind == E.TypeAnnotationKinds.Expression then
		priority = 3
	else
		priority = 2
	end
	return position, priority
end

local function collectExplicit(doc: Types.DocLike): { Types.TypeAnnotation }
	local result: { Types.TypeAnnotation } = {}

	Walk.walk(doc.root, function(node: Types.Node)
		local kind = node.kind
		if kind == E.Statements.Local then
			local variables = node.variables
			if variables then
				for i = 1, #variables do
					addVariable(result, variables[i], node, doc)
				end
			end
		elseif kind == E.Expressions.Function then
			addParameters(result, node.parameters, node, doc)
			local vararg = node.vararg
			if vararg then
				add(result, E.TypeAnnotationKinds.Vararg, node, vararg.name, vararg.type_, nil, doc)
			end
			add(result, E.TypeAnnotationKinds.Return, node, node.displayName, node.returnType, nil, doc)
		elseif kind == E.Statements.For then
			local variable = node.variable
			if variable then
				addVariable(result, variable, node, doc)
			end
		elseif kind == E.Statements.ForIn then
			local variables = node.variables
			if variables then
				for i = 1, #variables do
					addVariable(result, variables[i], node, doc)
				end
			end
		elseif kind == E.Expressions.ConditionalBinding then
			add(
				result,
				E.TypeAnnotationKinds.ConditionalBinding,
				node,
				node.name,
				node.type_,
				node.variable,
				doc
			)
		elseif kind == E.Expressions.TypeCast then
			add(result, E.TypeAnnotationKinds.Cast, node, nil, node.type_, nil, doc)
		elseif kind == E.Statements.TypeAlias then
			add(result, E.TypeAnnotationKinds.TypeAlias, node, node.name, node.type_, nil, doc)
		elseif kind == E.Statements.Declare then
			if node.isFunction then
				addParameters(result, node.parameters, node, doc)
				add(result, E.TypeAnnotationKinds.Return, node, node.name, node.type_, nil, doc)
			else
				add(result, E.TypeAnnotationKinds.Declare, node, node.name, node.type_, nil, doc)
			end
		end
	end)
	return result
end

local function sortAnnotations(result: { Types.TypeAnnotation }): { Types.TypeAnnotation }
	table.sort(result, function(a: Types.TypeAnnotation, b: Types.TypeAnnotation): boolean
		local aPosition, aPriority = annotationSortKey(a)
		local bPosition, bPriority = annotationSortKey(b)
		if aPosition ~= bPosition then
			return aPosition < bPosition
		end
		if aPriority ~= bPriority then
			return aPriority < bPriority
		end
		return a.text < b.text
	end)
	return result
end

-- Combines explicit annotations with an already computed inferred list.
function TypeAnnotations.combine(doc: Types.DocLike, inferred: { Types.TypeAnnotation }): { Types.TypeAnnotation }
	local result = collectExplicit(doc)
	for i = 1, #inferred do
		result[#result + 1] = inferred[i]
	end
	return sortAnnotations(result)
end

function TypeAnnotations.list(doc: Types.DocLike, inferTypes: boolean?): { Types.TypeAnnotation }
	if inferTypes == true then
		local TypeInference = require(script.Parent.TypeInference)
		return TypeAnnotations.combine(doc, TypeInference.infer(doc))
	end
	return sortAnnotations(collectExplicit(doc))
end

return TypeAnnotations
