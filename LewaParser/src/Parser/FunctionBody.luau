--!native
--!optimize 2
-- Function parameter lists, return types, and bodies.
-- Used by function statements, local functions, and function expressions.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Scopes = require(script.Parent.Scopes)
local Cst = require(script.Parent.Cst)

local FunctionBody = {}

-- `firstTok` is the `function` token. `info` can hold displayName, isMethod,
-- attributes, attributeDetails, and statementName.
function FunctionBody.parseRest(p: Types.ParserState, firstTok: Types.Token, info: Types.FunctionParseInfo?): Types.Node
	info = info or {}
	Scopes.push(p)
	p.functionDepth += 1

	local openGenericsTok: Types.Token? = nil
	local closeGenericsTok: Types.Token? = nil
	local generics: { Types.Node }? = nil
	if Cursor.at(p, T.Lt) then
		openGenericsTok = Cursor.cur(p)
		generics = p.ops.parseGenerics(p)
		closeGenericsTok = p.prev
	end
	local openTok = Cursor.expect(p, T.LParen, "'(' after function name")

	local parameters: { Types.Node } = {}
	local vararg: Types.Node? = nil
	local isVararg = false
	local storeCst = p.storeCstData
	local commaPositions: { Types.Position }? = nil
	local colonPositions: { Types.Position }? = nil
	local varargColonTok: Types.Token? = nil
	if not Cursor.at(p, T.RParen) then
		while true do
			local tok = Cursor.cur(p)
			if tok.kind == T.DotDotDot then
				Cursor.advance(p)
				local ty = nil
				local colonTok = Cursor.eat(p, T.Colon)
				if colonTok then
					varargColonTok = colonTok
					ty = p.ops.parseType(p)
				end
				vararg = Factory.node(p, E.TypeParams.Variadic, tok, {
					name = "...",
					type_ = ty,
				})
				isVararg = true
				local commaTok = Cursor.eat(p, T.Comma)
				if commaTok then
					if storeCst then
						local list = commaPositions
						if not list then
							list = {}
							commaPositions = list
						end
						list[#list + 1] = Cst.position(commaTok)
					end
					if Cursor.at(p, T.RParen) then
						break
					end
				else
					break
				end
			else
				local nameTok = Cursor.expect(p, T.Name, "parameter name")
				local ty = nil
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
					ty = p.ops.parseType(p)
				end
				local variable: Types.Variable = Scopes.declareToken(p, nameTok.value :: string, E.VariableKinds.Parameter, nameTok, ty)
				local param = Factory.node(p, E.TypeParams.Parameter, nameTok, {
					name = nameTok.value,
					type_ = ty,
					variable = variable,
					isVararg = false,
				})
				variable.location = param.location
				parameters[#parameters + 1] = param
				local commaTok = Cursor.eat(p, T.Comma)
				if commaTok then
					if storeCst then
						local list = commaPositions
						if not list then
							list = {}
							commaPositions = list
						end
						list[#list + 1] = Cst.position(commaTok)
					end
					if Cursor.at(p, T.RParen) then
						break
					end
				else
					break
				end
			end
		end
	end
	local closeTok = Cursor.expect(p, T.RParen, "')' to close function parameters")

	local returnType = nil
	local returnColonTok = Cursor.eat(p, T.Colon)
	if returnColonTok then
		returnType = p.ops.parseType(p)
	end

	local selfVariable: Types.Variable? = nil
	if info.isMethod then
		-- Methods get an implicit self local that is never reported as unused.
		selfVariable = Scopes.declare(p, "self", E.VariableKinds.Self, {
			implicit = true,
			nameRange = { firstTok.startIndex, firstTok.startIndex - 1 },
			location = {
				begin = { line = firstTok.line, column = firstTok.column },
				end_ = { line = firstTok.line, column = firstTok.column },
			},
		})
	end

	local body = p.ops.parseBlock(p)
	local endTok = Cursor.expect(p, T.End, "'end' to close function")
	Scopes.pop(p)
	p.functionDepth -= 1

	local attributes = info.attributes
	local node = Factory.node(p, E.Expressions.Function, firstTok, {
		parameters = parameters,
		vararg = vararg,
		isVararg = isVararg,
		returnType = returnType,
		body = body,
		generics = generics,
		isMethod = info.isMethod == true,
		selfVariable = selfVariable,
		displayName = info.displayName,
		attributes = attributes,
		attributeDetails = info.attributeDetails,
	})
	if storeCst then
		Cst.setPosition(p, node, "functionKeywordPosition", firstTok)
		Cst.setPosition(p, node, "openGenericsPosition", openGenericsTok)
		Cst.setPosition(p, node, "closeGenericsPosition", closeGenericsTok)
		Cst.setPosition(p, node, "openPosition", openTok)
		Cst.setPosition(p, node, "closePosition", closeTok)
		Cst.setPosition(p, node, "returnColonPosition", returnColonTok)
		Cst.setPosition(p, node, "endPosition", endTok)
		local cst = node.cst or {}
		node.cst = cst
		cst.commaPositions = commaPositions or {}
		cst.colonPositions = colonPositions or {}
		cst.varargColonPosition = if varargColonTok then Cst.position(varargColonTok) else nil
	end

	for i = 1, #parameters do
		parameters[i].variable.declaration = node
	end
	return node
end

return FunctionBody
