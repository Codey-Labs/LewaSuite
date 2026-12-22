--!native
--!optimize 2
-- Local and const declarations, local/const functions, and function declarations.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Scopes = require(script.Parent.Scopes)
local Cst = require(script.Parent.Cst)
local Expressions = require(script.Parent.Expressions)

local Declarations = {}

local function parseFunctionName(p: Types.ParserState): (string, { string }, string?, Types.Token)
	local first = Cursor.expect(p, T.Name, "function name")
	local firstName = first.value :: string
	local parts: { string } = { firstName }
	while Cursor.at(p, T.Dot) do
		Cursor.advance(p)
		local tok = Cursor.expect(p, T.Name, "name after '.'")
		parts[#parts + 1] = tok.value :: string
	end
	local method: string? = nil
	if Cursor.at(p, T.Colon) then
		Cursor.advance(p)
		local tok = Cursor.expect(p, T.Name, "method name after ':'")
		method = tok.value :: string
	end
	local name = table.concat(parts, ".")
	if method then
		name ..= ":" .. method
	end
	return name, parts, method, first
end

local function parseLocalValues(p: Types.ParserState, requireEquals: boolean): (Types.Token?, { Types.Node }, { Types.Position }?)
	local equalsTok = Cursor.eat(p, T.Eq)
	if requireEquals and not equalsTok then
		Factory.fail(p, "expected '=' after const bindings", p.tokens[p.pos])
	end
	local values: { Types.Node }
	local valueCommas: { Types.Position }? = nil
	if equalsTok then
		if not Cursor.canStartExpression(p.tokens[p.pos].kind, p) then
			Factory.fail(p, "expected expression after '='", p.tokens[p.pos])
		end
		if p.storeCstData then
			values, valueCommas = Expressions.parseExprListWithCst(p)
		else
			values = Expressions.parseExprList(p)
		end
	else
		values = {}
	end
	return equalsTok, values, valueCommas
end

function Declarations.parseFunctionStatement(
	p: Types.ParserState,
	attributes: Types.Node?,
	attributeDetails: { Types.AttributeDetail }?
): Types.Node
	local startTok = Cursor.expect(p, T.Function, "'function'")
	local name, parts, method, firstTok = parseFunctionName(p)
	local targetVariable = nil
	if #parts == 1 and method == nil then
		targetVariable = Scopes.resolve(p, firstTok.value :: string)
		if targetVariable ~= nil then
			targetVariable.writes += 1
			local extra = targetVariable.extraNameRanges
			if extra == nil then
				extra = {}
				targetVariable.extraNameRanges = extra
			end
			extra[#extra + 1] = { firstTok.startIndex, firstTok.endIndex }
			if targetVariable.constant then
				targetVariable.constWrites = (targetVariable.constWrites or 0) + 1
			end
		end
	end
	local func = p.ops.parseFunctionRest(p, startTok, {
		displayName = name,
		isMethod = method ~= nil,
		attributes = attributes,
		attributeDetails = attributeDetails,
	})
	local node = Factory.node(p, E.Statements.Function, startTok, {
		name = name,
		parts = parts,
		method = method,
		func = func,
		variable = targetVariable,
		assignsConst = targetVariable ~= nil and targetVariable.constant == true,
		attributes = attributes,
		attributeDetails = attributeDetails,
		firstSegmentRange = { firstTok.startIndex, firstTok.endIndex },
	})
	if p.storeCstData then
		Cst.setPosition(p, node, "functionKeywordPosition", startTok)
	end
	return node
end

local function registerExport(p: Types.ParserState, name: string, tok: Types.Token): boolean
	local seen = p.exportedValueNames
	if seen == nil then
		seen = {}
		p.exportedValueNames = seen
	end
	if seen[name] ~= nil then
		Factory.recordError(p, `Duplicate exported identifier '{name}'`, tok)
		return false
	end
	seen[name] = tok
	return true
end

local function parseLocalDeclaration(
	p: Types.ParserState,
	startTok: Types.Token,
	isConst: boolean,
	attributes: Types.Node?,
	attributeDetails: { Types.AttributeDetail }?,
	isExported: boolean?,
	keywordTok: Types.Token?
): Types.Node
	local keyword = if isConst then "const" else "local"
	local exported = isExported == true
	if Cursor.at(p, T.Function) then
		local functionTok = Cursor.advance(p)
		local nameTok = Cursor.expect(p, T.Name, (if exported then "export function" else keyword .. " function") .. " name")
		-- Declare before the body so recursion resolves to this variable.
		local kind = if isConst or exported then E.VariableKinds.Const else E.VariableKinds.LocalFunction
		local variable = Scopes.declareToken(p, nameTok.value, kind, nameTok)
		if isConst or exported then
			variable.constant = true
		end
		if exported and registerExport(p, nameTok.value :: string, nameTok) then
			variable.exported = true
		end
		local func = p.ops.parseFunctionRest(p, functionTok, {
			displayName = nameTok.value,
			isMethod = false,
			attributes = attributes,
			attributeDetails = attributeDetails,
		})
		local node = Factory.node(p, E.Statements.LocalFunction, startTok, {
			name = nameTok.value,
			variable = variable,
			func = func,
			attributes = attributes,
			attributeDetails = attributeDetails,
			isConst = isConst or exported,
			keyword = if exported then "export" else keyword,
			exported = exported,
		})
		variable.declaration = node
		if p.storeCstData then
			Cst.setPosition(p, node, "localKeywordPosition", if exported then functionTok else startTok)
			Cst.setPosition(p, node, "functionKeywordPosition", functionTok)
		end
		return node
	end

	local nameToks: { Types.Token } = {}
	local typeNodes: { Types.Node? } = {}
	local colonPositions: { Types.Position }? = nil
	local nameCommas: { Types.Position }? = nil
	local storeCst = p.storeCstData
	local nameContext = if exported then "export local" else keyword
	if exported and isConst then
		nameContext = "export const"
	end
	while true do
		local tok = Cursor.expect(p, T.Name, nameContext .. " variable name")
		nameToks[#nameToks + 1] = tok
		local typeNode = nil
		local colonTok = Cursor.eat(p, T.Colon)
		if colonTok then
			if storeCst then
				local list = colonPositions
				if not list then
					list = {}
					colonPositions = list
				end
				list[#list + 1] = Cst.position(colonTok)
			end
			typeNode = p.ops.parseType(p)
		end
		typeNodes[#nameToks] = typeNode
		local commaTok = Cursor.eat(p, T.Comma)
		if not commaTok then
			break
		end
		if storeCst then
			local list = nameCommas
			if not list then
				list = {}
				nameCommas = list
			end
			list[#list + 1] = Cst.position(commaTok)
		end
	end

	local values: { Types.Node } = {}
	local valueCommas: { Types.Position }? = nil
	local equalsTok: Types.Token? = nil
	if isConst or p.tokens[p.pos].kind == T.Eq then
		local ok, resultEquals, resultValues, resultCommas = pcall(parseLocalValues, p, isConst)
		if ok then
			equalsTok = resultEquals
			values = resultValues
			valueCommas = resultCommas
		else
			local failure = resultEquals
			if type(failure) == "table" and failure.__lewa then
				local names: { string } = {}
				for i = 1, #nameToks do
					names[i] = nameToks[i].value :: string
				end
				local partial = Factory.node(p, E.Statements.Local, startTok, {
					names = names,
					values = {},
					variables = {},
					isConst = isConst,
					keyword = if exported then "export" else keyword,
					exported = exported,
				})
				Cst.setPosition(p, partial, "equalsPosition", equalsTok)
				failure.partial = partial
				error(failure, 0)
			end
			error(failure, 0)
		end
	end

	-- Names become visible only after their initializers.
	local variables: { Types.Variable } = {}
	local names: { string } = {}
	local variableKind = if isConst then E.VariableKinds.Const else E.VariableKinds.Local
	for i = 1, #nameToks do
		local tok = nameToks[i]
		local name = tok.value :: string
		names[i] = name
		local variable = Scopes.declareToken(p, name, variableKind, tok, typeNodes[i])
		if isConst then
			variable.constant = true
		end
		if exported and registerExport(p, name, tok) then
			variable.exported = true
		end
		variables[i] = variable
	end

	local node = Factory.node(p, E.Statements.Local, startTok, {
		names = names,
		variables = variables,
		values = values,
		isConst = isConst,
		keyword = if exported then "export" else keyword,
		exported = exported,
	})
	for i = 1, #variables do
		variables[i].declaration = node
	end
	if storeCst then
		Cst.setPosition(p, node, "localKeywordPosition", keywordTok or startTok)
		Cst.setPosition(p, node, "equalsPosition", equalsTok)
		local cst = node.cst or {}
		node.cst = cst
		cst.colonPositions = colonPositions or {}
		local commaPositions: { Types.Position } = {}
		local nameCommaList = nameCommas or {}
		for i = 1, #nameCommaList do
			commaPositions[#commaPositions + 1] = nameCommaList[i]
		end
		local valueCommaList = valueCommas or {}
		for i = 1, #valueCommaList do
			commaPositions[#commaPositions + 1] = valueCommaList[i]
		end
		cst.commaPositions = commaPositions
		cst.nameCommaPositions = nameCommas or {}
		cst.valueCommaPositions = valueCommaList
	end
	return node
end

function Declarations.parseLocal(
	p: Types.ParserState,
	attributes: Types.Node?,
	attributeDetails: { Types.AttributeDetail }?
): Types.Node
	local startTok = Cursor.expect(p, T.Local, "'local'")
	return parseLocalDeclaration(p, startTok, false, attributes, attributeDetails)
end

function Declarations.parseConst(
	p: Types.ParserState,
	attributes: Types.Node?,
	attributeDetails: { Types.AttributeDetail }?
): Types.Node
	local startTok = Cursor.cur(p)
	if startTok.kind ~= T.Name or startTok.value ~= "const" then
		Factory.fail(p, "expected 'const'", startTok)
	end
	Cursor.advance(p)
	return parseLocalDeclaration(p, startTok, true, attributes, attributeDetails)
end

function Declarations.parseExportValue(
	p: Types.ParserState,
	attributes: Types.Node?,
	attributeDetails: { Types.AttributeDetail }?
): Types.Node
	local exportTok = Cursor.cur(p)
	if exportTok.kind ~= T.Name or exportTok.value ~= "export" then
		Factory.fail(p, "expected 'export'", exportTok)
	end
	Cursor.advance(p)
	if p.functionDepth ~= 0 or p.scopeDepth ~= 1 then
		Factory.recordError(p, "'export' may only be applied to top-level statements", exportTok)
	end
	if p.hasModuleReturn then
		Factory.recordError(p, "Exporting values is not compatible with top-level return (export/return conflict)", exportTok)
	end
	p.hasValueExport = true
	local hasAttributes = attributes ~= nil and #attributes > 0
	local current = Cursor.cur(p)

	if current.kind == T.Local then
		local localTok = Cursor.advance(p)
		if Cursor.at(p, T.Function) then
			Factory.recordError(p, "'export' must be followed by an identifier or 'function'; try removing 'local'", exportTok)
			return parseLocalDeclaration(p, exportTok, true, attributes, attributeDetails, true, localTok)
		end
		if hasAttributes then
			Factory.recordError(p, "Expected 'function' after export declaration with attribute", current)
		end
		return parseLocalDeclaration(p, exportTok, false, attributes, attributeDetails, true, localTok)
	elseif current.kind == T.Function then
		return parseLocalDeclaration(p, exportTok, true, attributes, attributeDetails, true)
	elseif current.kind == T.Name and current.value == "const" then
		local constTok = Cursor.advance(p)
		if Cursor.at(p, T.Function) then
			Factory.recordError(p, "'export' must be followed by an identifier or 'function'; try removing 'const'", exportTok)
			return parseLocalDeclaration(p, exportTok, true, attributes, attributeDetails, true, constTok)
		end
		if hasAttributes then
			Factory.recordError(p, "Expected 'function' after export declaration with attribute", current)
		end
		return parseLocalDeclaration(p, exportTok, true, attributes, attributeDetails, true, constTok)
	end
	Factory.fail(p, "'export' must be followed by 'local', 'const', or 'function'", exportTok)
end

return Declarations
