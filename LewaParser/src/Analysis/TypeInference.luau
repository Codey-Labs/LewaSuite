-- Opt-in type inference for Doc:TypeAnnotations(true). Builds on the parser's
-- resolved variables and explicit type nodes. Loaded lazily by TypeAnnotations.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local TypesUnparser = require(script.Parent.Parent.Unparser.Types)

local TypeInference = {}

local ANY = { tag = "any" }
local UNKNOWN = { tag = "unknown" }
local NIL = { tag = "nil" }
local BOOLEAN = { tag = "boolean" }
local NUMBER = { tag = "number" }
local STRING = { tag = "string" }

local ZERO_LOCATION = { begin = { line = 0, column = 0 }, end_ = { line = 0, column = 0 } }
local syntheticU = {
	indent = "    ",
	level = 0,
	ops = {
		expr = function()
			return "any"
		end,
	},
}

local function makeSynthetic(kind: Types.Symbol, fields: { [string]: Types.NodeValue }?): Types.Node
	local node: Types.Node = {
		kind = kind,
		startIndex = 1,
		endIndex = 0,
		location = ZERO_LOCATION,
	}
	if fields then
		for key, value in pairs(fields) do
			node[key] = value
		end
	end
	return node
end

local function toTypeNode(t, seen): Types.Node
	if t == nil or t == UNKNOWN or t == ANY then
		return makeSynthetic(E.Types.Name, { name = "any" })
	end
	local tag = t.tag
	if tag == "any" or tag == "unknown" or tag == "library" then
		return makeSynthetic(E.Types.Name, { name = "any" })
	elseif tag == "nil" then
		return makeSynthetic(E.Types.Name, { name = "nil" })
	elseif tag == "boolean" then
		return makeSynthetic(E.Types.Name, { name = "boolean" })
	elseif tag == "number" then
		return makeSynthetic(E.Types.Name, { name = "number" })
	elseif tag == "string" then
		return makeSynthetic(E.Types.Name, { name = "string" })
	elseif tag == "typevar" then
		return makeSynthetic(E.Types.Name, { name = t.name })
	elseif tag == "named" then
		local base = makeSynthetic(E.Types.Name, { name = t.name })
		if t.args and #t.args > 0 then
			local args = {}
			for i = 1, #t.args do
				args[i] = toTypeNode(t.args[i], seen)
			end
			return makeSynthetic(E.Types.Generic, { base = base, arguments = args })
		end
		return base
	end
	local active = seen or {}
	if active[t] then
		return makeSynthetic(E.Types.Name, { name = "any" })
	end
	active[t] = true
	local result: Types.Node
	if tag == "optional" then
		result = makeSynthetic(E.Types.Optional, { type_ = toTypeNode(t.inner, active) })
	elseif tag == "union" or tag == "intersection" then
		local kind = if tag == "union" then E.Types.Union else E.Types.Intersection
		local parts = t.parts
		local acc = toTypeNode(parts[1], active)
		for i = 2, #parts do
			acc = makeSynthetic(kind, { left = acc, right = toTypeNode(parts[i], active) })
		end
		result = acc
	elseif tag == "table" then
		local fields = {}
		if t.array ~= nil then
			fields[#fields + 1] = makeSynthetic(E.TypeFields.Value, { type_ = toTypeNode(t.array, active) })
		end
		for i = 1, #t.fields do
			local field = t.fields[i]
			fields[#fields + 1] = makeSynthetic(E.TypeFields.Property, {
				name = field.name,
				type_ = toTypeNode(field.type, active),
			})
		end
		for i = 1, #t.indexers do
			local entry = t.indexers[i]
			fields[#fields + 1] = makeSynthetic(E.TypeFields.Key, {
				key = toTypeNode(entry.key, active),
				value = toTypeNode(entry.value, active),
			})
		end
		result = makeSynthetic(E.Types.Table, { fields = fields })
	elseif tag == "function" then
		local parameters = {}
		for i = 1, #t.params do
			local param = t.params[i]
			parameters[#parameters + 1] = makeSynthetic(E.TypeParams.Parameter, {
				name = param.name,
				type_ = toTypeNode(param.type, active),
				isVararg = false,
			})
		end
		if t.vararg ~= nil then
			parameters[#parameters + 1] = makeSynthetic(E.TypeParams.Variadic, {
				name = "...",
				type_ = toTypeNode(t.vararg, active),
			})
		end
		result = makeSynthetic(E.Types.Function, {
			parameters = parameters,
			returns = toTypeNode(t.returns, active),
			generics = nil,
		})
	elseif tag == "tuple" then
		local items = {}
		for i = 1, #t.items do
			items[i] = toTypeNode(t.items[i], active)
		end
		result = makeSynthetic(E.Types.Tuple, { items = items })
	elseif tag == "variadic" then
		result = makeSynthetic(E.Types.Variadic, { type_ = toTypeNode(t.inner, active) })
	else
		result = makeSynthetic(E.Types.Name, { name = "any" })
	end
	active[t] = nil
	return result
end

local function renderType(t): string
	return TypesUnparser.typeExpr(syntheticU, toTypeNode(t), 0)
end

local function renderInfo(t): (Types.Node, string)
	local node = toTypeNode(t)
	return node, TypesUnparser.typeExpr(syntheticU, node, 0)
end

local function sameType(a, b): boolean
	if a == b then
		return true
	end
	if a == nil or b == nil then
		return false
	end
	return renderType(a) == renderType(b)
end

local function makeOptional(inner)
	if inner == nil or inner == UNKNOWN then
		return UNKNOWN
	end
	if inner == ANY or inner == NIL or inner.tag == "any" or inner.tag == "nil" then
		return inner
	end
	if inner.tag == "optional" then
		return inner
	end
	return { tag = "optional", inner = inner }
end

local function addUnionPart(parts, seen: { [string]: boolean }, t, state): ()
	if t == nil or t == UNKNOWN then
		return
	end
	if t == ANY or t.tag == "any" then
		state.anyType = true
		return
	end
	if t == NIL or t.tag == "nil" then
		state.hasNil = true
		return
	end
	if t.tag == "optional" then
		addUnionPart(parts, seen, t.inner, state)
		state.hasNil = true
		return
	end
	if t.tag == "union" then
		for i = 1, #t.parts do
			addUnionPart(parts, seen, t.parts[i], state)
		end
		return
	end
	local key = renderType(t)
	if not seen[key] then
		seen[key] = true
		parts[#parts + 1] = t
	end
end

local function join(a, b)
	if a == nil then
		return b
	end
	if b == nil then
		return a
	end
	if a == UNKNOWN then
		return b
	end
	if b == UNKNOWN then
		return a
	end
	if a == ANY or b == ANY or a.tag == "any" or b.tag == "any" then
		return ANY
	end
	local parts = {}
	local state = { hasNil = false, anyType = false }
	local seen = {}
	addUnionPart(parts, seen, a, state)
	addUnionPart(parts, seen, b, state)
	if state.anyType then
		return ANY
	end
	if #parts == 0 then
		return if state.hasNil then NIL else UNKNOWN
	end
	if #parts == 1 then
		return if state.hasNil then makeOptional(parts[1]) else parts[1]
	end
	local combined = { tag = "union", parts = parts }
	return if state.hasNil then makeOptional(combined) else combined
end

local function makeIntersection(a, b)
	if a == nil or a == UNKNOWN then
		return b
	end
	if b == nil or b == UNKNOWN then
		return a
	end
	if a == ANY or b == ANY or a.tag == "any" or b.tag == "any" then
		return ANY
	end
	if sameType(a, b) then
		return a
	end
	local parts = {}
	local function push(t)
		if t.tag == "intersection" then
			for i = 1, #t.parts do
				push(t.parts[i])
			end
			return
		end
		for i = 1, #parts do
			if sameType(parts[i], t) then
				return
			end
		end
		parts[#parts + 1] = t
	end
	push(a)
	push(b)
	if #parts == 1 then
		return parts[1]
	end
	return { tag = "intersection", parts = parts }
end

local function dropNil(t)
	if t == nil then
		return UNKNOWN
	end
	if t == UNKNOWN or t == ANY or t.tag == "any" or t.tag == "unknown" then
		return t
	end
	if t == NIL or t.tag == "nil" then
		return UNKNOWN
	end
	if t.tag == "optional" then
		return t.inner
	end
	if t.tag == "union" then
		local result = nil
		for i = 1, #t.parts do
			local part = t.parts[i]
			if part.tag ~= "nil" then
				result = if result == nil then part else join(result, part)
			end
		end
		return result or UNKNOWN
	end
	return t
end

local function firstReturn(t)
	if t == nil then
		return UNKNOWN
	end
	if t.tag == "tuple" then
		if #t.items == 0 then
			return NIL
		end
		return t.items[1]
	elseif t.tag == "variadic" then
		return t.inner or ANY
	end
	return t
end

local function makeReturnPack(types)
	if #types == 0 then
		return NIL
	elseif #types == 1 then
		return types[1]
	end
	return { tag = "tuple", items = types }
end

local function joinReturnPack(existing, incoming)
	if existing == nil then
		return incoming
	end
	local existingItems = if existing.tag == "tuple" then existing.items else { existing }
	local incomingItems = if incoming.tag == "tuple" then incoming.items else { incoming }
	local count = math.max(#existingItems, #incomingItems)
	if count == 1 then
		return join(existingItems[1], incomingItems[1])
	end
	local items = {}
	for i = 1, count do
		items[i] = join(existingItems[i] or NIL, incomingItems[i] or NIL)
	end
	return { tag = "tuple", items = items }
end

local function returnPackFromType(t)
	if t == nil then
		return { UNKNOWN }
	end
	if t.tag == "tuple" then
		return t.items
	end
	return { firstReturn(t) }
end

local function named(name: string, args)
	return { tag = "named", name = name, args = args or {} }
end

local function newTable()
	return { tag = "table", fields = {}, fieldMap = {}, indexers = {}, array = nil }
end

local function addField(t, name: string, ty): boolean
	local existing = t.fieldMap[name]
	if existing ~= nil then
		local merged = join(existing, ty)
		if not sameType(merged, existing) then
			t.fieldMap[name] = merged
			for i = 1, #t.fields do
				if t.fields[i].name == name then
					t.fields[i].type = merged
					break
				end
			end
			return true
		end
		return false
	end
	t.fieldMap[name] = ty
	t.fields[#t.fields + 1] = { kind = "property", name = name, type = ty }
	return true
end

local function addArray(t, ty): boolean
	if t.array == nil then
		t.array = ty
		return ty ~= UNKNOWN
	end
	local merged = join(t.array, ty)
	if not sameType(merged, t.array) then
		t.array = merged
		return true
	end
	return false
end

local function addIndexer(t, keyType, valueType): boolean
	for i = 1, #t.indexers do
		local entry = t.indexers[i]
		if sameType(entry.key, keyType) then
			local merged = join(entry.value, valueType)
			if not sameType(merged, entry.value) then
				entry.value = merged
				return true
			end
			return false
		end
	end
	t.indexers[#t.indexers + 1] = { key = keyType, value = valueType }
	return true
end

local function isUnknownLike(t): boolean
	return t == nil or t == UNKNOWN or t.tag == "unknown"
end

local function isAnyLike(t): boolean
	return t == ANY or (t ~= nil and t.tag == "any")
end

-- Forward declarations for mutually recursive functions.
local parseTypeNode
local resolveAliasType
local lookupFieldType
local lookupIndexType
local iterateTableType
local inferFunction
local inferExpr
local inferStatement
local inferBlock
local callFunctionValue

parseTypeNode = function(ctx, node: Types.Node?, typeVars)
	if node == nil then
		return UNKNOWN
	end
	local kind = node.kind
	if kind == E.Types.Name then
		local name = node.name :: string
		if typeVars and typeVars[name] ~= nil then
			return typeVars[name]
		end
		if name == "nil" then
			return NIL
		elseif name == "boolean" then
			return BOOLEAN
		elseif name == "number" then
			return NUMBER
		elseif name == "string" then
			return STRING
		elseif name == "any" or name == "unknown" then
			return ANY
		end
		local result = named(name)
		result.owner = ctx
		return result
	elseif kind == E.Types.BoolLiteral then
		return BOOLEAN
	elseif kind == E.Types.StringLiteral then
		return STRING
	elseif kind == E.Types.Optional then
		return makeOptional(parseTypeNode(ctx, node.type_, typeVars))
	elseif kind == E.Types.Union then
		return join(parseTypeNode(ctx, node.left, typeVars), parseTypeNode(ctx, node.right, typeVars))
	elseif kind == E.Types.Intersection then
		return makeIntersection(parseTypeNode(ctx, node.left, typeVars), parseTypeNode(ctx, node.right, typeVars))
	elseif kind == E.Types.Parentheses then
		return parseTypeNode(ctx, node.type_, typeVars)
	elseif kind == E.Types.Generic then
		local base = node.base
		local name = if base and base.kind == E.Types.Name then base.name else "any"
		local args = {}
		local arguments = node.arguments or {}
		for i = 1, #arguments do
			local arg = arguments[i]
			if arg.kind == E.Types.Variadic then
				args[i] = if arg.type_ then parseTypeNode(ctx, arg.type_, typeVars) else ANY
			else
				args[i] = parseTypeNode(ctx, arg, typeVars)
			end
		end
		local result = named(name, args)
		result.owner = ctx
		return result
	elseif kind == E.Types.Tuple then
		local items = {}
		local nodeItems = node.items or {}
		for i = 1, #nodeItems do
			items[i] = if nodeItems[i] then parseTypeNode(ctx, nodeItems[i], typeVars) else ANY
		end
		return { tag = "tuple", items = items }
	elseif kind == E.Types.Variadic then
		return { tag = "variadic", inner = if node.type_ then parseTypeNode(ctx, node.type_, typeVars) else ANY }
	elseif kind == E.Types.Typeof then
		local expr = node.expression
		if expr ~= nil then
			local known = ctx.exprTypes and ctx.exprTypes[expr]
			if known ~= nil then
				return known
			end
			return inferExpr(ctx, expr) or UNKNOWN
		end
		return UNKNOWN
	elseif kind == E.Types.Table then
		local result = newTable()
		local fields = node.fields or {}
		for i = 1, #fields do
			local field = fields[i]
			if field.kind == E.TypeFields.Property then
				addField(result, field.name, parseTypeNode(ctx, field.type_, typeVars))
			elseif field.kind == E.TypeFields.Key then
				addIndexer(
					result,
					parseTypeNode(ctx, field.key, typeVars),
					parseTypeNode(ctx, field.value, typeVars)
				)
			else
				addArray(result, parseTypeNode(ctx, field.type_, typeVars))
			end
		end
		return result
	elseif kind == E.Types.Function then
		local fnType = { tag = "function", params = {}, returns = UNKNOWN, vararg = nil }
		local innerVars = typeVars
		if node.generics and #node.generics > 0 then
			innerVars = {}
			if typeVars then
				for key, value in pairs(typeVars) do
					innerVars[key] = value
				end
			end
			for i = 1, #node.generics do
				local gen = node.generics[i]
				innerVars[gen.name] = named(gen.name)
			end
		end
		local parameters = node.parameters or {}
		for i = 1, #parameters do
			local param = parameters[i]
			if param.kind == E.TypeParams.Variadic then
				fnType.vararg = if param.type_ then parseTypeNode(ctx, param.type_, innerVars) else ANY
			else
				fnType.params[#fnType.params + 1] = {
					name = param.name,
					type = if param.type_ then parseTypeNode(ctx, param.type_, innerVars) else ANY,
				}
			end
		end
		fnType.returns = if node.returns then parseTypeNode(ctx, node.returns, innerVars) else NIL
		return fnType
	end
	return UNKNOWN
end

resolveAliasType = function(ctx, t, seen: { [string]: boolean }?)
	if t == nil or t.tag ~= "named" then
		return t
	end
	local alias = ctx.aliases[t.name]
	local aliasCtx = ctx
	if not alias and t.owner ~= nil and t.owner ~= ctx and t.owner.aliases ~= nil then
		alias = t.owner.aliases[t.name]
		if alias then
			aliasCtx = t.owner
		end
	end
	if not alias then
		return t
	end
	local active = seen or {}
	if active[t.name] then
		return t
	end
	active[t.name] = true
	local typeVars = {}
	for i = 1, #alias.params do
		typeVars[alias.params[i]] = (t.args and t.args[i]) or UNKNOWN
	end
	return parseTypeNode(aliasCtx, alias.node, typeVars)
end

lookupFieldType = function(ctx, t, name: string, seen: { [string]: boolean }?)
	if t == nil or isUnknownLike(t) then
		return UNKNOWN
	end
	if isAnyLike(t) then
		return ANY
	end
	local tag = t.tag
	if tag == "library" then
		return t.fields[name] or UNKNOWN
	elseif tag == "named" then
		local resolved = resolveAliasType(ctx, t, seen)
		if resolved ~= t then
			return lookupFieldType(ctx, resolved, name, seen)
		end
		if t.name == "Array" or t.name == "ReadonlyArray" then
			return UNKNOWN
		end
		return UNKNOWN
	elseif tag == "optional" then
		return lookupFieldType(ctx, t.inner, name, seen)
	elseif tag == "union" then
		local result = nil
		for i = 1, #t.parts do
			local part = lookupFieldType(ctx, t.parts[i], name, seen)
			result = if result == nil then part else join(result, part)
		end
		return result or UNKNOWN
	elseif tag == "intersection" then
		local result = nil
		for i = 1, #t.parts do
			local part = lookupFieldType(ctx, t.parts[i], name, seen)
			if not isUnknownLike(part) then
				result = if result == nil then part else join(result, part)
			end
		end
		return result or UNKNOWN
	elseif tag == "table" then
		local direct = t.fieldMap[name]
		if direct ~= nil then
			return direct
		end
		local result = nil
		for i = 1, #t.indexers do
			local entry = t.indexers[i]
			if isUnknownLike(entry.key) or isAnyLike(entry.key) or entry.key == STRING or entry.key.tag == "string" then
				result = if result == nil then entry.value else join(result, entry.value)
			end
		end
		return result or UNKNOWN
	end
	return UNKNOWN
end

local function collectTableIndexValue(t, indexType, result): ()
	local function collect(value)
		if value ~= nil then
			result.value = if result.value == nil then value else join(result.value, value)
		end
	end
	local unknownIndex = isUnknownLike(indexType) or isAnyLike(indexType)
	local numberIndex = indexType == NUMBER or (indexType ~= nil and indexType.tag == "number")
	local stringIndex = indexType == STRING or (indexType ~= nil and indexType.tag == "string")
	if unknownIndex then
		collect(t.array)
		for i = 1, #t.fields do
			collect(t.fields[i].type)
		end
		for i = 1, #t.indexers do
			collect(t.indexers[i].value)
		end
		return
	end
	if numberIndex then
		collect(t.array)
	end
	if stringIndex then
		for i = 1, #t.fields do
			collect(t.fields[i].type)
		end
	end
	for i = 1, #t.indexers do
		local entry = t.indexers[i]
		local keyMatches = unknownIndex
			or numberIndex and (entry.key == NUMBER or entry.key.tag == "number")
			or stringIndex and (entry.key == STRING or entry.key.tag == "string")
			or isUnknownLike(entry.key)
			or isAnyLike(entry.key)
			or sameType(entry.key, indexType)
		if keyMatches then
			collect(entry.value)
		end
	end
end

lookupIndexType = function(ctx, t, indexType, _indexExpr: Types.Node?, seen: { [string]: boolean }?)
	if t == nil or isUnknownLike(t) then
		return UNKNOWN
	end
	if isAnyLike(t) then
		return ANY
	end
	local tag = t.tag
	if tag == "named" then
		local resolved = resolveAliasType(ctx, t, seen)
		if resolved ~= t then
			return lookupIndexType(ctx, resolved, indexType, nil, seen)
		end
		if t.name == "Array" or t.name == "ReadonlyArray" then
			if t.args and t.args[1] then
				return t.args[1]
			end
		elseif t.name == "Map" or t.name == "ReadonlyMap" then
			if t.args and t.args[2] then
				return t.args[2]
			end
		end
		return UNKNOWN
	elseif tag == "optional" then
		return lookupIndexType(ctx, t.inner, indexType, nil, seen)
	elseif tag == "union" then
		local result = nil
		for i = 1, #t.parts do
			local part = lookupIndexType(ctx, t.parts[i], indexType, nil, seen)
			result = if result == nil then part else join(result, part)
		end
		return result or UNKNOWN
	elseif tag == "intersection" then
		local result = nil
		for i = 1, #t.parts do
			local part = lookupIndexType(ctx, t.parts[i], indexType, nil, seen)
			if not isUnknownLike(part) then
				result = if result == nil then part else join(result, part)
			end
		end
		return result or UNKNOWN
	elseif tag == "table" then
		local result = { value = nil }
		collectTableIndexValue(t, indexType, result)
		return result.value or UNKNOWN
	end
	return UNKNOWN
end

iterateTableType = function(ctx, t, seen: { [string]: boolean }?)
	if t == nil or isUnknownLike(t) then
		return UNKNOWN, UNKNOWN
	end
	if isAnyLike(t) then
		return ANY, ANY
	end
	local tag = t.tag
	if tag == "named" then
		local resolved = resolveAliasType(ctx, t, seen)
		if resolved ~= t then
			return iterateTableType(ctx, resolved, seen)
		end
		if t.name == "Array" or t.name == "ReadonlyArray" then
			return NUMBER, ((t.args and t.args[1]) or UNKNOWN)
		elseif t.name == "Map" or t.name == "ReadonlyMap" then
			return ((t.args and t.args[1]) or UNKNOWN), ((t.args and t.args[2]) or UNKNOWN)
		end
		return UNKNOWN, UNKNOWN
	elseif tag == "optional" then
		return iterateTableType(ctx, t.inner, seen)
	elseif tag == "union" then
		local keyType = nil
		local valueType = nil
		for i = 1, #t.parts do
			local k, v = iterateTableType(ctx, t.parts[i], seen)
			keyType = if keyType == nil then k else join(keyType, k)
			valueType = if valueType == nil then v else join(valueType, v)
		end
		return keyType or UNKNOWN, valueType or UNKNOWN
	elseif tag == "table" then
		local keyType = nil
		local valueType = nil
		local function add(k, v)
			if k ~= nil then
				keyType = if keyType == nil then k else join(keyType, k)
			end
			if v ~= nil then
				valueType = if valueType == nil then v else join(valueType, v)
			end
		end
		if t.array ~= nil then
			add(NUMBER, t.array)
		end
		if #t.fields > 0 then
			local fieldValue = nil
			for i = 1, #t.fields do
				fieldValue = if fieldValue == nil then t.fields[i].type else join(fieldValue, t.fields[i].type)
			end
			add(STRING, fieldValue)
		end
		for i = 1, #t.indexers do
			add(t.indexers[i].key, t.indexers[i].value)
		end
		return keyType or UNKNOWN, valueType or UNKNOWN
	end
	return UNKNOWN, UNKNOWN
end

-- Built-in library and global signatures -----------------------------------

local function fnType(params, returns, vararg)
	local list = {}
	for i = 1, #params do
		list[i] = { type = params[i] }
	end
	return { tag = "function", params = list, returns = returns, vararg = vararg }
end

local function buildLibraries()
	local libraries = {}
	local mathFields = {
		abs = fnType({ NUMBER }, NUMBER),
		acos = fnType({ NUMBER }, NUMBER),
		asin = fnType({ NUMBER }, NUMBER),
		atan = fnType({ NUMBER }, NUMBER),
		atan2 = fnType({ NUMBER, NUMBER }, NUMBER),
		ceil = fnType({ NUMBER }, NUMBER),
		clamp = fnType({ NUMBER, NUMBER, NUMBER }, NUMBER),
		cos = fnType({ NUMBER }, NUMBER),
		cosh = fnType({ NUMBER }, NUMBER),
		deg = fnType({ NUMBER }, NUMBER),
		exp = fnType({ NUMBER }, NUMBER),
		floor = fnType({ NUMBER }, NUMBER),
		fmod = fnType({ NUMBER, NUMBER }, NUMBER),
		log = fnType({ NUMBER }, NUMBER),
		log10 = fnType({ NUMBER }, NUMBER),
		max = fnType({ NUMBER }, NUMBER, NUMBER),
		min = fnType({ NUMBER }, NUMBER, NUMBER),
		modf = fnType({ NUMBER }, NUMBER),
		pow = fnType({ NUMBER, NUMBER }, NUMBER),
		rad = fnType({ NUMBER }, NUMBER),
		random = fnType({}, NUMBER, NUMBER),
		round = fnType({ NUMBER }, NUMBER),
		sign = fnType({ NUMBER }, NUMBER),
		sin = fnType({ NUMBER }, NUMBER),
		sinh = fnType({ NUMBER }, NUMBER),
		sqrt = fnType({ NUMBER }, NUMBER),
		tan = fnType({ NUMBER }, NUMBER),
		tanh = fnType({ NUMBER }, NUMBER),
		pi = NUMBER,
		huge = NUMBER,
	}
	libraries.math = { tag = "library", name = "math", fields = mathFields }

	local stringFields = {
		byte = fnType({ STRING }, NUMBER),
		char = fnType({}, STRING, NUMBER),
		find = fnType({ STRING, STRING }, makeOptional(NUMBER)),
		format = fnType({ STRING }, STRING, ANY),
		gmatch = fnType({ STRING, STRING }, UNKNOWN),
		gsub = fnType({ STRING, STRING }, STRING),
		len = fnType({ STRING }, NUMBER),
		lower = fnType({ STRING }, STRING),
		match = fnType({ STRING, STRING }, UNKNOWN),
		rep = fnType({ STRING, NUMBER }, STRING),
		reverse = fnType({ STRING }, STRING),
		split = fnType({ STRING, STRING }, newTable()),
		sub = fnType({ STRING, NUMBER }, STRING),
		upper = fnType({ STRING }, STRING),
	}
	libraries.string = { tag = "library", name = "string", fields = stringFields }

	local tableFields = {
		concat = fnType({ newTable() }, STRING),
		create = fnType({}, newTable(), ANY),
		find = fnType({ newTable() }, makeOptional(NUMBER)),
		freeze = fnType({ newTable() }, ANY),
		insert = fnType({ newTable() }, NIL),
		remove = fnType({ newTable() }, ANY),
		sort = fnType({ newTable() }, NIL),
		unpack = fnType({ newTable() }, UNKNOWN),
	}
	libraries.table = { tag = "library", name = "table", fields = tableFields }
	libraries.os = {
		tag = "library",
		name = "os",
		fields = {
			clock = fnType({}, NUMBER),
			time = fnType({}, NUMBER),
			difftime = fnType({ NUMBER, NUMBER }, NUMBER),
			date = fnType({}, UNKNOWN, ANY),
		},
	}
	libraries.coroutine = {
		tag = "library",
		name = "coroutine",
		fields = {
			status = fnType({ ANY }, STRING),
			create = fnType({ ANY }, UNKNOWN),
			resume = fnType({ ANY }, UNKNOWN),
			wrap = fnType({ ANY }, UNKNOWN),
			yield = fnType({}, UNKNOWN, ANY),
		},
	}
	libraries.task = {
		tag = "library",
		name = "task",
		fields = {
			wait = fnType({ makeOptional(NUMBER) }, NUMBER, NUMBER),
			spawn = fnType({ ANY }, UNKNOWN, ANY),
			defer = fnType({ ANY }, UNKNOWN, ANY),
			delay = fnType({ NUMBER, ANY }, UNKNOWN, ANY),
		},
	}
	libraries.debug = {
		tag = "library",
		name = "debug",
		fields = {
			traceback = fnType({ ANY }, STRING),
			info = fnType({ ANY }, UNKNOWN),
		},
	}
	return libraries
end

local builtinLibraries = buildLibraries()

local builtinGlobals = {
	print = fnType({}, NIL, ANY),
	warn = fnType({}, NIL, ANY),
	tostring = fnType({ ANY }, STRING),
	tonumber = fnType({ ANY }, makeOptional(NUMBER)),
	type = fnType({ ANY }, STRING),
	typeof = fnType({ ANY }, STRING),
	error = fnType({ ANY }, UNKNOWN, ANY),
	require = fnType({ ANY }, UNKNOWN),
	rawequal = fnType({ ANY, ANY }, BOOLEAN),
	tick = fnType({}, NUMBER),
	time = fnType({}, NUMBER),
	wait = fnType({ makeOptional(NUMBER) }, NUMBER),
	select = fnType({ ANY }, UNKNOWN, ANY),
	unpack = fnType({ ANY }, UNKNOWN, ANY),
	pairs = fnType({ ANY }, UNKNOWN),
	ipairs = fnType({ ANY }, UNKNOWN),
	next = fnType({ ANY }, UNKNOWN),
	assert = fnType({ ANY }, ANY, ANY),
	setmetatable = fnType({ ANY, ANY }, ANY),
	rawget = fnType({ ANY, ANY }, ANY),
}

local function resolveGlobalType(ctx, name: string)
	local assigned = ctx.globalTypes[name]
	if assigned ~= nil then
		return assigned
	end
	local builtin = builtinGlobals[name]
	if builtin ~= nil then
		return builtin
	end
	local library = builtinLibraries[name]
	if library ~= nil then
		return library
	end
	return UNKNOWN
end

-- Inference state helpers ----------------------------------------------------

local function updateHint(ctx, variable: Types.Variable, ty): boolean
	local old = ctx.varHints[variable]
	local merged = if old == nil then ty else join(old, ty)
	if old == nil then
		ctx.varHints[variable] = merged
		return ty ~= UNKNOWN
	end
	if not sameType(merged, old) then
		ctx.varHints[variable] = merged
		return true
	end
	return false
end

local function constrainVar(ctx, variable: Types.Variable, ty): ()
	if ctx.explicitVars[variable] ~= nil or ty == nil or ty == UNKNOWN then
		return
	end
	if updateHint(ctx, variable, ty) then
		ctx.changed = true
	end
	local old = ctx.varTypes[variable]
	local merged = if old == nil then ty else join(old, ty)
	if old == nil or not sameType(merged, old) then
		ctx.varTypes[variable] = merged
	end
end

local function initVar(ctx, variable: Types.Variable, ty): ()
	if ctx.explicitVars[variable] ~= nil then
		return
	end
	local hint = ctx.varHints[variable]
	ctx.varTypes[variable] = if hint ~= nil then join(ty, hint) else ty
end

local function joinVar(ctx, variable: Types.Variable, ty): ()
	if ctx.explicitVars[variable] ~= nil or ty == nil then
		return
	end
	if updateHint(ctx, variable, ty) then
		ctx.changed = true
	end
	local old = ctx.varTypes[variable]
	local merged = if old == nil then ty else join(old, ty)
	if old == nil or not sameType(merged, old) then
		ctx.varTypes[variable] = merged
	end
end

local function assignGlobal(ctx, name: string, ty): ()
	local old = ctx.globalTypes[name]
	local merged = if old == nil then ty else join(old, ty)
	if old == nil or not sameType(merged, old) then
		ctx.globalTypes[name] = merged
		ctx.changed = true
	end
end

local function setGlobal(ctx, name: string, ty): ()
	local old = ctx.globalTypes[name]
	ctx.globalTypes[name] = ty
	if old == nil or not sameType(old, ty) then
		ctx.changed = true
	end
end

local function constrainExpr(ctx, expr: Types.Node?, ty): ()
	if expr == nil then
		return
	end
	local kind = expr.kind
	if kind == E.Expressions.Parentheses then
		constrainExpr(ctx, expr.expression, ty)
	elseif kind == E.Expressions.Local and expr.variable ~= nil then
		constrainVar(ctx, expr.variable, ty)
		local old = ctx.exprTypes[expr]
		ctx.exprTypes[expr] = if old ~= nil then join(old, ty) else ty
	end
end

local function constrainUnknownExpr(ctx, expr: Types.Node?, exprType, ty): ()
	if isUnknownLike(exprType) then
		constrainExpr(ctx, expr, ty)
	end
end

local function pushScope(ctx): ()
	ctx.scopes[#ctx.scopes + 1] = {}
end

local function popScope(ctx): ()
	ctx.scopes[#ctx.scopes] = nil
end

local function declareName(ctx, name: string?, variable: Types.Variable?): ()
	if not name or not variable then
		return
	end
	local scope = ctx.scopes[#ctx.scopes]
	if scope then
		scope[name] = variable
	end
end

local function resolveLocalName(ctx, name: string): Types.Variable?
	for i = #ctx.scopes, 1, -1 do
		local scope = ctx.scopes[i]
		local variable = scope[name]
		if variable then
			return variable
		end
	end
	return nil
end

local function blockAlwaysReturns(block: Types.Node?): boolean
	if not block or not block.statements then
		return false
	end
	local stmts = block.statements
	for i = 1, #stmts do
		local stmt = stmts[i]
		local kind = stmt.kind
		if kind == E.Statements.Return then
			return true
		elseif kind == E.Statements.Do then
			if blockAlwaysReturns(stmt.body) then
				return true
			end
		elseif kind == E.Statements.If then
			if stmt.elseBlock and blockAlwaysReturns(stmt.thenBlock) and blockAlwaysReturns(stmt.elseBlock) then
				local all = true
				for j = 1, #(stmt.elseIfs or {}) do
					if not blockAlwaysReturns(stmt.elseIfs[j].block) then
						all = false
						break
					end
				end
				if all then
					return true
				end
			end
		elseif kind == E.Statements.While then
			local condition = stmt.condition
			if condition ~= nil and condition.kind == E.Expressions.Bool and condition.value == true then
				return true
			end
		end
	end
	return false
end

local function mutableTableForExpr(ctx, expr: Types.Node?, objectType)
	if expr == nil then
		return nil
	end
	local kind = expr.kind
	if kind == E.Expressions.Parentheses then
		return mutableTableForExpr(ctx, expr.expression, objectType)
	end
	local targetVar: Types.Variable? = nil
	local globalName: string? = nil
	if kind == E.Expressions.Local and expr.variable ~= nil then
		targetVar = expr.variable
	elseif kind == E.Expressions.Global then
		globalName = expr.name
	else
		return nil
	end
	local current = objectType
	if current == UNKNOWN then
		local tableType = newTable()
		if targetVar then
			joinVar(ctx, targetVar, tableType)
		elseif globalName then
			assignGlobal(ctx, globalName, tableType)
		end
		return tableType
	end
	if current ~= nil and current.tag == "table" then
		return current
	end
	if current ~= nil and current.tag == "named" then
		local resolved = resolveAliasType(ctx, current)
		if resolved ~= current and resolved.tag == "table" then
			return resolved
		end
	end
	return nil
end

local function assignFieldTarget(ctx, target: Types.Node, valueType): ()
	local objectType = ctx.exprTypes[target.object]
	local tableType = mutableTableForExpr(ctx, target.object, objectType)
	if tableType == nil then
		return
	end
	if target.kind == E.Expressions.Field then
		if addField(tableType, target.name, valueType) and ctx.globalTypes[target.object.name or ""] == tableType then
			ctx.changed = true
		end
	elseif target.kind == E.Expressions.Index then
		local indexExpr = target.index
		if indexExpr and indexExpr.kind == E.Expressions.String then
			addField(tableType, indexExpr.value, valueType)
		else
			local indexType = ctx.exprTypes[indexExpr] or UNKNOWN
			if indexType == NUMBER or (indexType ~= nil and indexType.tag == "number") then
				addArray(tableType, valueType)
			else
				addIndexer(tableType, indexType, valueType)
			end
		end
	end
end

callFunctionValue = function(
	ctx,
	fn,
	argTypes,
	_argExprs: { Types.Node },
	skipSelf: boolean?,
	_seen
)
	if fn == nil or isUnknownLike(fn) then
		return UNKNOWN
	end
	if isAnyLike(fn) then
		return ANY
	end
	if fn.tag == "named" then
		local resolved = resolveAliasType(ctx, fn)
		if resolved ~= fn then
			return callFunctionValue(ctx, resolved, argTypes, _argExprs, skipSelf, _seen)
		end
		return UNKNOWN
	elseif fn.tag == "union" then
		local result = nil
		for i = 1, #fn.parts do
			local called = callFunctionValue(ctx, fn.parts[i], argTypes, _argExprs, skipSelf, _seen)
			result = if result == nil then called else join(result, called)
		end
		return result or UNKNOWN
	elseif fn.tag ~= "function" then
		return UNKNOWN
	end
	local offset = if skipSelf and fn.params[1] ~= nil and fn.params[1].name == "self" then 1 else 0
	for i = 1 + offset, #fn.params do
		local param = fn.params[i]
		local argIndex = i - offset
		if param.variable ~= nil and argIndex <= #argTypes then
			constrainVar(ctx, param.variable, argTypes[argIndex])
		end
	end
	return firstReturn(fn.returns)
end

local function functionReturnPack(ctx, calleeType, seen)
	if calleeType == nil or isUnknownLike(calleeType) or isAnyLike(calleeType) then
		return nil
	end
	if calleeType.tag == "named" then
		local resolved = resolveAliasType(ctx, calleeType, seen)
		if resolved ~= calleeType then
			return functionReturnPack(ctx, resolved, seen)
		end
		return nil
	elseif calleeType.tag == "union" then
		local result = nil
		for i = 1, #calleeType.parts do
			local pack = functionReturnPack(ctx, calleeType.parts[i], seen)
			if pack ~= nil then
				result = joinReturnPack(result, makeReturnPack(pack))
			end
		end
		return if result == nil then nil else returnPackFromType(result)
	elseif calleeType.tag == "function" then
		return returnPackFromType(calleeType.returns)
	end
	return nil
end

local inferTableExpr
local inferBinaryExpr
local inferCallExpr
local inferIfExpr

inferFunction = function(ctx, func: Types.Node, seedVariable: Types.Variable?, selfType)
	local explicitReturn = nil
	if seedVariable ~= nil then
		ctx.seededFunctions[seedVariable] = func
	end
	if func.returnType ~= nil then
		explicitReturn = parseTypeNode(ctx, func.returnType)
	end
	local fnType = ctx.funcTypeObjects[func]
	if fnType == nil then
		fnType = { tag = "function", params = {}, returns = UNKNOWN, vararg = nil }
		ctx.funcTypeObjects[func] = fnType
	end
	fnType.params = {}
	fnType.returns = if explicitReturn ~= nil then explicitReturn else (ctx.funcReturnHints[func] or UNKNOWN)
	fnType.vararg = nil
	if func.vararg then
		if func.vararg.type_ then
			fnType.vararg = parseTypeNode(ctx, func.vararg.type_)
		else
			fnType.vararg = ANY
		end
	end
	pushScope(ctx)
	if func.isMethod and func.selfVariable ~= nil then
		local selfVariable = func.selfVariable
		if ctx.explicitVars[selfVariable] == nil then
			ctx.varTypes[selfVariable] = selfType or UNKNOWN
		end
		declareName(ctx, "self", selfVariable)
	end
	local parameters = func.parameters or {}
	for i = 1, #parameters do
		local param = parameters[i]
		local variable = param.variable
		local paramType
		if variable ~= nil and ctx.explicitVars[variable] ~= nil then
			paramType = ctx.explicitVars[variable]
		elseif param.type_ then
			paramType = parseTypeNode(ctx, param.type_)
		else
			paramType = if variable ~= nil and ctx.varHints[variable] ~= nil then ctx.varHints[variable] else UNKNOWN
		end
		if variable ~= nil then
			ctx.varTypes[variable] = paramType
			declareName(ctx, param.name, variable)
		end
		fnType.params[#fnType.params + 1] = {
			name = param.name,
			type = paramType,
			variable = variable,
		}
	end
	if seedVariable ~= nil then
		ctx.varTypes[seedVariable] = fnType
	end
	local frame = { func = func, returns = nil }
	ctx.funcStack[#ctx.funcStack + 1] = frame
	inferBlock(ctx, func.body)
	ctx.funcStack[#ctx.funcStack] = nil
	popScope(ctx)
	local finalReturns
	if explicitReturn ~= nil then
		finalReturns = explicitReturn
	else
		local ret = frame.returns
		if ret == nil then
			ret = NIL
		end
		if not blockAlwaysReturns(func.body) then
			ret = join(ret, NIL)
		end
		local oldHint = ctx.funcReturnHints[func]
		if oldHint == nil then
			ctx.funcReturnHints[func] = ret
			if ret ~= UNKNOWN then
				ctx.changed = true
			end
			finalReturns = ret
		else
			local merged = joinReturnPack(oldHint, ret)
			if not sameType(merged, oldHint) then
				ctx.funcReturnHints[func] = merged
				ctx.changed = true
			end
			finalReturns = ctx.funcReturnHints[func]
		end
	end
	fnType.returns = finalReturns
	for i = 1, #fnType.params do
		local param = fnType.params[i]
		if param.variable ~= nil and ctx.explicitVars[param.variable] == nil then
			param.type = ctx.varTypes[param.variable] or ctx.varHints[param.variable] or param.type
		end
	end
	if seedVariable ~= nil then
		ctx.varTypes[seedVariable] = fnType
	end
	local key = renderType(fnType)
	local oldKey = ctx.funcKeys[func]
	if oldKey ~= nil and oldKey ~= key then
		ctx.changed = true
	end
	ctx.funcKeys[func] = key
	return fnType
end

inferTableExpr = function(ctx, node: Types.Node)
	local result = newTable()
	local items = node.items or {}
	for i = 1, #items do
		local item = items[i]
		if item.kind == E.TableItems.Value then
			local valueType = inferExpr(ctx, item.value)
			addArray(result, valueType)
		elseif item.kind == E.TableItems.NameKey then
			local valueType = inferExpr(ctx, item.value)
			addField(result, item.name, valueType)
		elseif item.kind == E.TableItems.Key then
			local keyType = inferExpr(ctx, item.key)
			local valueType = inferExpr(ctx, item.value)
			if item.key.kind == E.Expressions.String then
				addField(result, item.key.value, valueType)
			else
				addIndexer(result, keyType, valueType)
			end
		end
	end
	return result
end

inferBinaryExpr = function(ctx, node: Types.Node)
	local leftType = inferExpr(ctx, node.left)
	local rightType = inferExpr(ctx, node.right)
	local op = node.op
	if op == E.BinaryOps.And then
		if leftType == NIL or (leftType ~= nil and leftType.tag == "optional") then
			return join(rightType, NIL)
		end
		return rightType
	elseif op == E.BinaryOps.Or then
		return join(dropNil(leftType), rightType)
	elseif op == E.BinaryOps.Eq
		or op == E.BinaryOps.Ne
		or op == E.BinaryOps.Lt
		or op == E.BinaryOps.Le
		or op == E.BinaryOps.Gt
		or op == E.BinaryOps.Ge
	then
		if op ~= E.BinaryOps.Eq and op ~= E.BinaryOps.Ne then
			if leftType == NUMBER and isUnknownLike(rightType) then
				constrainExpr(ctx, node.right, NUMBER)
			elseif rightType == NUMBER and isUnknownLike(leftType) then
				constrainExpr(ctx, node.left, NUMBER)
			elseif leftType == STRING and isUnknownLike(rightType) then
				constrainExpr(ctx, node.right, STRING)
			elseif rightType == STRING and isUnknownLike(leftType) then
				constrainExpr(ctx, node.left, STRING)
			end
		end
		return BOOLEAN
	elseif op == E.BinaryOps.Concat then
		constrainUnknownExpr(ctx, node.left, leftType, STRING)
		constrainUnknownExpr(ctx, node.right, rightType, STRING)
		return STRING
	end
	-- Arithmetic operators return number and constrain unknown operands.
	constrainUnknownExpr(ctx, node.left, leftType, NUMBER)
	constrainUnknownExpr(ctx, node.right, rightType, NUMBER)
	return NUMBER
end

inferCallExpr = function(ctx, node: Types.Node)
	local callee = node.callee
	local method = node.method
	local calleeType
	local objectType = nil
	if method then
		objectType = inferExpr(ctx, callee)
		if objectType == STRING or (objectType ~= nil and objectType.tag == "string") then
			calleeType = lookupFieldType(ctx, builtinLibraries.string, method)
		else
			calleeType = lookupFieldType(ctx, objectType, method)
		end
	else
		calleeType = inferExpr(ctx, callee)
	end
	local args = node.args or {}
	local argTypes = {}
	for i = 1, #args do
		argTypes[i] = inferExpr(ctx, args[i])
	end
	if not method and callee.kind == E.Expressions.Global then
		local name = callee.name
		if name == "assert" then
			return dropNil(argTypes[1] or UNKNOWN)
		elseif name == "setmetatable" then
			return argTypes[1] or UNKNOWN
		elseif name == "rawget" then
			if argTypes[1] ~= nil and argTypes[2] ~= nil then
				return lookupIndexType(ctx, argTypes[1], argTypes[2], args[2], nil)
			end
			return UNKNOWN
		elseif name == "require" then
			if ctx.requireTypes then
				local resolved = ctx.requireTypes[node]
				if resolved ~= nil then
					return resolved
				end
			end
			return UNKNOWN
		elseif name == "pairs" or name == "ipairs" or name == "next" then
			return UNKNOWN
		end
	end
	local resultType = callFunctionValue(ctx, calleeType, argTypes, args, method ~= nil, nil)
	local pack = functionReturnPack(ctx, calleeType, nil)
	if pack ~= nil then
		ctx.callReturnPacks[node] = pack
	end
	return resultType
end

inferIfExpr = function(ctx, node: Types.Node)
	inferExpr(ctx, node.condition)
	local result = inferExpr(ctx, node.thenValue)
	local elseIfs = node.elseIfs or {}
	for i = 1, #elseIfs do
		local branch = elseIfs[i]
		inferExpr(ctx, branch.condition)
		result = join(result, inferExpr(ctx, branch.value))
	end
	if node.elseValue ~= nil then
		result = join(result, inferExpr(ctx, node.elseValue))
	else
		result = join(result, NIL)
	end
	return result
end

inferExpr = function(ctx, node: Types.Node)
	if node == nil then
		return UNKNOWN
	end
	local existing = ctx.exprTypes[node]
	if existing ~= nil then
		return existing
	end
	local kind = node.kind
	local ty
	if kind == E.Expressions.Number or kind == E.Expressions.Integer then
		ty = NUMBER
	elseif kind == E.Expressions.String then
		ty = STRING
	elseif kind == E.Expressions.Bool then
		ty = BOOLEAN
	elseif kind == E.Expressions.Nil then
		ty = NIL
	elseif kind == E.Expressions.Varargs then
		ty = UNKNOWN
	elseif kind == E.Expressions.InterpolatedString then
		local segments = node.segments or {}
		for i = 1, #segments do
			local segment = segments[i]
			if segment.kind == E.StringParts.Expression and segment.expression ~= nil then
				inferExpr(ctx, segment.expression)
			end
		end
		ty = STRING
	elseif kind == E.Expressions.Local then
		local variable = node.variable
		if variable ~= nil then
			ty = ctx.varTypes[variable] or ctx.explicitVars[variable] or UNKNOWN
		else
			ty = UNKNOWN
		end
	elseif kind == E.Expressions.Global then
		ty = resolveGlobalType(ctx, node.name)
	elseif kind == E.Expressions.Parentheses then
		ty = inferExpr(ctx, node.expression)
	elseif kind == E.Expressions.TypeCast then
		inferExpr(ctx, node.expression)
		ty = parseTypeNode(ctx, node.type_)
	elseif kind == E.Expressions.Table then
		ty = inferTableExpr(ctx, node)
	elseif kind == E.Expressions.Function then
		ty = inferFunction(ctx, node, nil)
	elseif kind == E.Expressions.Binary then
		ty = inferBinaryExpr(ctx, node)
	elseif kind == E.Expressions.Unary then
		local operandType = inferExpr(ctx, node.operand)
		local op = node.op
		if op == E.UnaryOps.Not then
			ty = BOOLEAN
		elseif op == E.UnaryOps.Length then
			ty = NUMBER
		else
			constrainUnknownExpr(ctx, node.operand, operandType, NUMBER)
			ty = NUMBER
		end
	elseif kind == E.Expressions.Field then
		local objectType = inferExpr(ctx, node.object)
		ty = lookupFieldType(ctx, objectType, node.name)
	elseif kind == E.Expressions.Index then
		local objectType = inferExpr(ctx, node.object)
		local indexType = inferExpr(ctx, node.index)
		if node.index.kind == E.Expressions.String then
			ty = lookupFieldType(ctx, objectType, node.index.value)
		else
			ty = lookupIndexType(ctx, objectType, indexType, node.index, nil)
		end
	elseif kind == E.Expressions.Call then
		ty = inferCallExpr(ctx, node)
	elseif kind == E.Expressions.IfElse then
		ty = inferIfExpr(ctx, node)
	elseif kind == E.Expressions.ConditionalBinding then
		local valueType = inferExpr(ctx, node.value)
		local variable = node.variable
		if variable ~= nil and ctx.explicitVars[variable] == nil then
			local narrowed = dropNil(valueType)
			initVar(ctx, variable, narrowed)
		end
		ty = valueType
	else
		ty = UNKNOWN
	end
	ctx.exprTypes[node] = ty
	return ty
end

local function iteratorVarTypes(ctx, node: Types.Node)
	local iterators = node.iterators or {}
	local first = iterators[1]
	if first == nil then
		return UNKNOWN, UNKNOWN
	end
	if first.kind == E.Expressions.Global and first.name == "next" and iterators[2] then
		return iterateTableType(ctx, ctx.exprTypes[iterators[2]] or UNKNOWN, nil)
	end
	if first.kind == E.Expressions.Call and not first.method and first.callee and first.callee.kind == E.Expressions.Global then
		local name = first.callee.name
		local args = first.args or {}
		local argType = if args[1] then (ctx.exprTypes[args[1]] or UNKNOWN) else UNKNOWN
		if name == "pairs" or name == "next" then
			return iterateTableType(ctx, argType, nil)
		elseif name == "ipairs" then
			local _, valueType = iterateTableType(ctx, argType, nil)
			return NUMBER, valueType
		end
	end
	return iterateTableType(ctx, ctx.exprTypes[first] or UNKNOWN, nil)
end

local function functionPathContainer(ctx, parts: { string })
	local baseName = parts[1]
	local variable = resolveLocalName(ctx, baseName)
	local isGlobal = variable == nil
	local rootType
	if variable ~= nil then
		rootType = ctx.varTypes[variable] or UNKNOWN
	else
		rootType = ctx.globalTypes[baseName] or UNKNOWN
	end
	local rootTable
	if rootType ~= nil and rootType.tag == "table" then
		rootTable = rootType
	elseif isUnknownLike(rootType) then
		rootTable = newTable()
		if variable ~= nil then
			joinVar(ctx, variable, rootTable)
		else
			assignGlobal(ctx, baseName, rootTable)
		end
	else
		return nil, isGlobal, variable, baseName
	end
	local current = rootTable
	for i = 2, #parts - 1 do
		local part = parts[i]
		local existing = current.fieldMap[part]
		if existing == nil then
			local child = newTable()
			addField(current, part, child)
			current = child
		elseif existing.tag == "table" then
			current = existing
		else
			return nil, isGlobal, variable, baseName
		end
	end
	return current, isGlobal, variable, baseName
end

local function inferValueList(ctx, values)
	local result = {}
	local count = #values
	for i = 1, count do
		local value = values[i]
		local valueType = inferExpr(ctx, value)
		local pack = if i == count and value.kind == E.Expressions.Call then ctx.callReturnPacks[value] else nil
		if pack ~= nil then
			result[i] = pack[1] or valueType
			for j = 2, #pack do
				result[i + j - 1] = pack[j]
			end
		else
			result[i] = valueType
		end
	end
	return result
end

	inferStatement = function(ctx, node: Types.Node): ()
	local kind = node.kind
	if kind == E.Statements.Block then
		inferBlock(ctx, node)
	elseif kind == E.Statements.Local then
		local values = node.values or {}
		local valueTypes = inferValueList(ctx, values)
		local variables = node.variables or {}
		for i = 1, #variables do
			local variable = variables[i]
			if ctx.explicitVars[variable] == nil then
				local valueType = valueTypes[i]
				if valueType == nil then
					local seededFunc = ctx.seededFunctions[variable]
					local seededType = seededFunc and ctx.funcTypeObjects[seededFunc]
					valueType = if seededType ~= nil then seededType else NIL
				end
				initVar(ctx, variable, valueType)
			end
		end
		for i = 1, #variables do
			declareName(ctx, variables[i].name, variables[i])
		end
	elseif kind == E.Statements.LocalFunction then
		local variable = node.variable
		if variable ~= nil then
			declareName(ctx, node.name, variable)
		end
		inferFunction(ctx, node.func, variable)
	elseif kind == E.Statements.Function then
		local parts = node.parts or { node.name }
		local localVariable = nil
		local container = nil
		local isGlobal = false
		if #parts == 1 and not node.method then
			localVariable = resolveLocalName(ctx, node.name)
		elseif node.method then
			container, isGlobal = functionPathContainer(ctx, parts)
		end
		local fnType = inferFunction(ctx, node.func, localVariable, if node.method then container else nil)
		if localVariable ~= nil then
			joinVar(ctx, localVariable, fnType)
		elseif #parts == 1 and not node.method then
			setGlobal(ctx, node.name, fnType)
		else
			if container == nil and not node.method then
				container, isGlobal = functionPathContainer(ctx, parts)
			end
			if container ~= nil then
				local fieldName = if node.method then node.method else parts[#parts]
				if addField(container, fieldName, fnType) and isGlobal then
					ctx.changed = true
				end
			end
		end
	elseif kind == E.Statements.Assign then
		local values = node.values or {}
		local valueTypes = inferValueList(ctx, values)
		local targets = node.targets or {}
		for i = 1, #targets do
			local target = targets[i]
			inferExpr(ctx, target)
			local valueType = valueTypes[i] or NIL
			if target.kind == E.Expressions.Local and target.variable ~= nil then
				joinVar(ctx, target.variable, valueType)
				if ctx.explicitVars[target.variable] == nil then
					ctx.exprTypes[target] = ctx.varTypes[target.variable] or valueType
				end
			elseif target.kind == E.Expressions.Global then
				assignGlobal(ctx, target.name, valueType)
				ctx.exprTypes[target] = valueType
			elseif target.kind == E.Expressions.Field or target.kind == E.Expressions.Index then
				assignFieldTarget(ctx, target, valueType)
				ctx.exprTypes[target] = valueType
			end
		end
	elseif kind == E.Statements.CompoundAssign then
		local target = node.target
		local targetType = inferExpr(ctx, target)
		local valueType = inferExpr(ctx, node.value)
		local resultType
		if node.op == E.BinaryOps.Concat then
			constrainUnknownExpr(ctx, target, targetType, STRING)
			constrainUnknownExpr(ctx, node.value, valueType, STRING)
			resultType = STRING
		else
			constrainUnknownExpr(ctx, target, targetType, NUMBER)
			constrainUnknownExpr(ctx, node.value, valueType, NUMBER)
			resultType = NUMBER
		end
		if target.kind == E.Expressions.Local and target.variable ~= nil then
			joinVar(ctx, target.variable, resultType)
			if ctx.explicitVars[target.variable] == nil then
				ctx.exprTypes[target] = ctx.varTypes[target.variable] or resultType
			end
		elseif target.kind == E.Expressions.Global then
			assignGlobal(ctx, target.name, resultType)
			ctx.exprTypes[target] = resultType
		elseif target.kind == E.Expressions.Field or target.kind == E.Expressions.Index then
			assignFieldTarget(ctx, target, resultType)
			ctx.exprTypes[target] = resultType
		end
	elseif kind == E.Statements.Return then
		local values = node.values or {}
		local valueTypes = inferValueList(ctx, values)
		local firstType = valueTypes[1] or NIL
		local frame = ctx.funcStack[#ctx.funcStack]
		if frame then
			frame.returns = joinReturnPack(frame.returns, makeReturnPack(valueTypes))
		else
			ctx.moduleReturnSeen = true
			ctx.moduleReturnType = if ctx.moduleReturnType == nil then firstType else join(ctx.moduleReturnType, firstType)
		end
	elseif kind == E.Statements.If then
		inferExpr(ctx, node.condition)
		inferBlock(ctx, node.thenBlock)
		local elseIfs = node.elseIfs or {}
		for i = 1, #elseIfs do
			inferExpr(ctx, elseIfs[i].condition)
			inferBlock(ctx, elseIfs[i].block)
		end
		if node.elseBlock then
			inferBlock(ctx, node.elseBlock)
		end
	elseif kind == E.Statements.While then
		inferExpr(ctx, node.condition)
		inferBlock(ctx, node.body)
	elseif kind == E.Statements.Repeat then
		inferBlock(ctx, node.body)
		inferExpr(ctx, node.condition)
	elseif kind == E.Statements.Do then
		inferBlock(ctx, node.body)
	elseif kind == E.Statements.For then
		local startType = inferExpr(ctx, node.start)
		local limitType = inferExpr(ctx, node.limit)
		constrainUnknownExpr(ctx, node.start, startType, NUMBER)
		constrainUnknownExpr(ctx, node.limit, limitType, NUMBER)
		if node.step then
			local stepType = inferExpr(ctx, node.step)
			constrainUnknownExpr(ctx, node.step, stepType, NUMBER)
		end
		local variable = node.variable
		pushScope(ctx)
		if variable ~= nil then
			if ctx.explicitVars[variable] == nil then
				initVar(ctx, variable, NUMBER)
			end
			declareName(ctx, variable.name, variable)
		end
		inferBlock(ctx, node.body)
		popScope(ctx)
	elseif kind == E.Statements.ForIn then
		local iterators = node.iterators or {}
		for i = 1, #iterators do
			inferExpr(ctx, iterators[i])
		end
		local keyType, valueType = iteratorVarTypes(ctx, node)
		local variables = node.variables or {}
		pushScope(ctx)
		for i = 1, #variables do
			local variable = variables[i]
			local inferred = if i == 1 then keyType elseif i == 2 then valueType else UNKNOWN
			if ctx.explicitVars[variable] == nil then
				initVar(ctx, variable, inferred)
			end
			declareName(ctx, variable.name, variable)
		end
		inferBlock(ctx, node.body)
		popScope(ctx)
	elseif kind == E.Statements.ExprStatement then
		inferExpr(ctx, node.expression)
	end
end

inferBlock = function(ctx, block: Types.Node?): ()
	if not block or not block.statements then
		return
	end
	pushScope(ctx)
	local statements = block.statements
	for i = 1, #statements do
		inferStatement(ctx, statements[i])
	end
	popScope(ctx)
end

local Walk = require(script.Parent.Parent.Doc.Walk)

local function setDeclaredPath(ctx, name: string, ty): ()
	local parts = string.split(name, ".")
	if #parts == 1 then
		setGlobal(ctx, name, ty)
		return
	end
	local rootName = parts[1]
	local rootType = ctx.globalTypes[rootName]
	if rootType == nil or rootType.tag ~= "table" then
		rootType = newTable()
		setGlobal(ctx, rootName, rootType)
	end
	local current = rootType
	for i = 2, #parts - 1 do
		local existing = current.fieldMap[parts[i]]
		if existing == nil or existing.tag ~= "table" then
			existing = newTable()
			addField(current, parts[i], existing)
		end
		current = existing
	end
	addField(current, parts[#parts], ty)
end

local function registerDeclare(ctx, node: Types.Node): ()
	if node.isFunction then
		local fn = { tag = "function", params = {}, returns = UNKNOWN, vararg = nil }
		local parameters = node.parameters or {}
		for i = 1, #parameters do
			local param = parameters[i]
			if param.kind == E.TypeParams.Variadic then
				fn.vararg = if param.type_ then parseTypeNode(ctx, param.type_) else ANY
			else
				fn.params[#fn.params + 1] = {
					name = param.name,
					type = if param.type_ then parseTypeNode(ctx, param.type_) else ANY,
				}
			end
		end
		fn.returns = if node.type_ then parseTypeNode(ctx, node.type_) else NIL
		setDeclaredPath(ctx, node.name, fn)
	elseif node.type_ ~= nil then
		setDeclaredPath(ctx, node.name, parseTypeNode(ctx, node.type_))
	end
end

local function buildInferredRecords(ctx): { Types.TypeAnnotation }
	local records: { Types.TypeAnnotation } = {}
	local doc = ctx.doc
	local variables = doc.variables
	for i = 1, #variables do
		local variable = variables[i]
		local declaration = variable.declaration
		if variable.type_ == nil and not variable.implicit and declaration ~= nil then
			local kind
			if variable.kind == E.VariableKinds.Parameter then
				kind = E.TypeAnnotationKinds.Parameter
			elseif variable.kind == E.VariableKinds.LoopVariable then
				kind = E.TypeAnnotationKinds.LoopVariable
			elseif declaration.kind == E.Expressions.ConditionalBinding then
				kind = E.TypeAnnotationKinds.ConditionalBinding
			elseif variable.kind == E.VariableKinds.Const then
				kind = E.TypeAnnotationKinds.Const
			else
				kind = E.TypeAnnotationKinds.Local
			end
			local typeNode, text = renderInfo(ctx.varTypes[variable] or UNKNOWN)
			records[#records + 1] = {
				kind = kind,
				name = variable.name,
				type_ = typeNode,
				text = text,
				variable = variable,
				owner = declaration,
				inferred = true,
			}
		end
	end
	for expr, exprType in pairs(ctx.exprTypes) do
		local typeNode, text = renderInfo(exprType)
		records[#records + 1] = {
			kind = E.TypeAnnotationKinds.Expression,
			name = nil,
			type_ = typeNode,
			text = text,
			variable = nil,
			owner = expr,
			inferred = true,
		}
	end
	return records
end

local function resetPass(ctx): ()
	ctx.exprTypes = {}
	ctx.varTypes = {}
	ctx.funcStack = {}
	ctx.scopes = {}
	ctx.callReturnPacks = {}
	ctx.moduleReturnSeen = false
	ctx.moduleReturnType = nil
	for variable, ty in pairs(ctx.explicitVars) do
		ctx.varTypes[variable] = ty
	end
end

local function createContext(doc: Types.DocLike, requireTypes)
	local ctx = {
		doc = doc,
		requireTypes = requireTypes,
		aliases = {},
		explicitVars = {},
		varHints = {},
		varTypes = {},
		globalTypes = {},
		exprTypes = {},
		callReturnPacks = {},
		funcReturnHints = {},
		funcKeys = {},
		funcTypeObjects = {},
		funcStack = {},
		scopes = {},
		seededFunctions = {},
		moduleReturnSeen = false,
		moduleReturnType = nil,
		changed = false,
	}
	Walk.walk(doc.root, function(node: Types.Node)
		if node.kind == E.Statements.TypeAlias then
			local params = {}
			local generics = node.generics or {}
			for i = 1, #generics do
				params[i] = generics[i].name
			end
			ctx.aliases[node.name] = { params = params, node = node.type_ }
		end
	end)
	local variables = doc.variables
	ctx.typeofExplicitVars = {}
	for i = 1, #variables do
		local variable = variables[i]
		if variable.type_ ~= nil then
			ctx.explicitVars[variable] = parseTypeNode(ctx, variable.type_)
			local hasTypeof = false
			Walk.walk(variable.type_, function(node: Types.Node)
				if node.kind == E.Types.Typeof then
					hasTypeof = true
				end
			end)
			if hasTypeof then
				ctx.typeofExplicitVars[#ctx.typeofExplicitVars + 1] = variable
			end
		end
	end
	Walk.walk(doc.root, function(node: Types.Node)
		if node.kind == E.Statements.Declare then
			registerDeclare(ctx, node)
		end
	end)
	ctx.changed = false
	return ctx
end

local function runPasses(ctx, maxPasses: number): ()
	for _ = 1, maxPasses do
		resetPass(ctx)
		ctx.changed = false
		inferBlock(ctx, ctx.doc.root)
		for i = 1, #ctx.typeofExplicitVars do
			local variable = ctx.typeofExplicitVars[i]
			local resolved = parseTypeNode(ctx, variable.type_)
			if not sameType(resolved, ctx.explicitVars[variable]) then
				ctx.explicitVars[variable] = resolved
				ctx.changed = true
			end
		end
		if not ctx.changed then
			break
		end
	end
end

local function computeModuleExportType(ctx)
	local exportedVariables = {}
	local variables = ctx.doc.variables
	for i = 1, #variables do
		local variable = variables[i]
		if variable.exported == true and not variable.implicit then
			exportedVariables[#exportedVariables + 1] = variable
		end
	end
	if #exportedVariables > 0 then
		local result = newTable()
		for i = 1, #exportedVariables do
			local variable = exportedVariables[i]
			local variableType = ctx.varTypes[variable] or ctx.explicitVars[variable] or UNKNOWN
			addField(result, variable.name, variableType)
		end
		return result, true
	end
	local returnType = if ctx.moduleReturnSeen then ctx.moduleReturnType else NIL
	return returnType, false
end

function TypeInference.infer(doc: Types.DocLike): { Types.TypeAnnotation }
	local ctx = createContext(doc, nil)
	runPasses(ctx, 12)
	return buildInferredRecords(ctx)
end

-- Infers every file in a project with resolved require targets. Exported
-- module types are iterated to a fixed point so cyclic requires converge.
function TypeInference.inferProject(files: { Types.ProjectFileLike }, targetsByFile, maxIterations: number?)
	local limit = maxIterations or 12
	local moduleTypes = {}
	local lastContexts = {}
	local lastExports = {}
	local changed = false
	local function inferFile(file)
		local requireTypes = {}
		local targets = targetsByFile and targetsByFile[file.id]
		if targets then
			for node, targetId in pairs(targets) do
				requireTypes[node] = moduleTypes[targetId] or UNKNOWN
			end
		end
		local ctx = createContext(file.doc, requireTypes)
		runPasses(ctx, 12)
		local exportType, exported = computeModuleExportType(ctx)
		return ctx, exportType, exported
	end

	for _ = 1, limit do
		changed = false
		for i = 1, #files do
			local file = files[i]
			local ctx, exportType, exported = inferFile(file)
			local old = moduleTypes[file.id]
			if old == nil or not sameType(old, exportType) then
				changed = true
			end
			moduleTypes[file.id] = exportType
			lastContexts[file.id] = ctx
			lastExports[file.id] = { type = exportType, exported = exported }
		end
		if not changed then
			break
		end
	end

	if changed then
		for i = 1, #files do
			local file = files[i]
			local ctx, exportType, exported = inferFile(file)
			lastContexts[file.id] = ctx
			lastExports[file.id] = { type = exportType, exported = exported }
		end
	end

	local results = {}
	for i = 1, #files do
		local file = files[i]
		local info = lastExports[file.id]
		local typeNode, text = renderInfo(info.type)
		results[file.id] = {
			exportType = { type_ = typeNode, text = text, exported = info.exported },
			exported = info.exported,
			inferred = buildInferredRecords(lastContexts[file.id]),
		}
	end
	return results
end

return TypeInference

