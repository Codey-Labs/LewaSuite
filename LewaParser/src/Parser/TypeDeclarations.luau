-- Type aliases, type functions, and declaration syntax:
--   type X<T> = ..., type function f() end, declare name: T, declare function f(...).
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Scopes = require(script.Parent.Scopes)
local Cst = require(script.Parent.Cst)

local TypeDeclarations = {}

-- Current token is Name "type". Checks whether a type declaration starts here.
function TypeDeclarations.looksLikeTypeDeclaration(p: Types.ParserState): boolean
	local tok = Cursor.cur(p)
	if tok.kind ~= T.Name or tok.value ~= "type" then
		return false
	end
	local next1 = Cursor.lookahead(p, 1)
	if next1.kind == T.Function then
		return true
	end
	if next1.kind ~= T.Name then
		return false
	end
	local offset = 2
	if Cursor.lookahead(p, offset).kind == T.Lt then
		offset += 1
		while true do
			local t = Cursor.lookahead(p, offset)
			if t.kind == T.Gt then
				offset += 1
				break
			elseif t.kind == T.Eof then
				return false
			end
			offset += 1
		end
	end
	return Cursor.lookahead(p, offset).kind == T.Eq
end

-- Current token is Name "export".
function TypeDeclarations.looksLikeExportType(p: Types.ParserState): boolean
	local tok = Cursor.cur(p)
	if tok.kind ~= T.Name or tok.value ~= "export" then
		return false
	end
	local next1 = Cursor.lookahead(p, 1)
	if next1.kind ~= T.Name or next1.value ~= "type" then
		return false
	end
	local next2 = Cursor.lookahead(p, 2)
	return next2.kind == T.Name or next2.kind == T.Function
end

function TypeDeclarations.parse(p: Types.ParserState, exported: boolean?): Types.Node
	local startTok = Cursor.cur(p)
	if exported then
		Cursor.advance(p) -- export
	end
	local typeTok = Cursor.expect(p, T.Name, "'type'") -- type
	if Cursor.at(p, T.Function) then
		local functionTok = Cursor.advance(p)
		local nameTok = Cursor.expect(p, T.Name, "type function name")
		Cursor.expect(p, T.LParen, "'(' after type function name")
		local parameters: { string } = {}
		local isVararg = false
		while not Cursor.at(p, T.RParen) do
			if Cursor.at(p, T.Eof) then
				Factory.fail(p, "expected ')' to close type function parameters", Cursor.cur(p))
			end
			if Cursor.eat(p, T.DotDotDot) then
				isVararg = true
			else
				local paramTok = Cursor.expect(p, T.Name, "type function parameter name")
				parameters[#parameters + 1] = paramTok.value :: string
			end
			if Cursor.eat(p, T.Comma) then
				if Cursor.at(p, T.RParen) then
					break
				end
			else
				break
			end
		end
		Cursor.expect(p, T.RParen, "')' to close type function parameters")
		p.functionDepth += 1
		local body = p.ops.parseBlock(p)
		p.functionDepth -= 1
		local endTok = Cursor.expect(p, T.End, "'end' to close type function")
		local node = Factory.node(p, E.Statements.TypeFunction, startTok, {
			name = nameTok.value,
			parameters = parameters,
			isVararg = isVararg,
			body = body,
			exported = exported == true,
		})
		if p.storeCstData then
			Cst.setPosition(p, node, "typeKeywordPosition", typeTok)
			Cst.setPosition(p, node, "functionKeywordPosition", functionTok)
			Cst.setPosition(p, node, "endPosition", endTok)
		end
		return node
	end

	local nameTok = Cursor.expect(p, T.Name, "type name")
	local openGenericsTok: Types.Token? = nil
	local closeGenericsTok: Types.Token? = nil
	local generics: { Types.Node }? = nil
	if Cursor.at(p, T.Lt) then
		openGenericsTok = Cursor.cur(p)
		generics = p.ops.parseGenerics(p)
		closeGenericsTok = p.prev
	end
	local equalsTok = Cursor.expect(p, T.Eq, "'=' after type name")
	local type_ = p.ops.parseType(p)
	local node = Factory.node(p, E.Statements.TypeAlias, startTok, {
		name = nameTok.value,
		generics = generics,
		type_ = type_,
		exported = exported == true,
		nameRange = { nameTok.startIndex, nameTok.endIndex },
	})
	if p.storeCstData then
		Cst.setPosition(p, node, "typeKeywordPosition", typeTok)
		Cst.setPosition(p, node, "namePosition", nameTok)
		Cst.setPosition(p, node, "openGenericsPosition", openGenericsTok)
		Cst.setPosition(p, node, "closeGenericsPosition", closeGenericsTok)
		Cst.setPosition(p, node, "equalsPosition", equalsTok)
	end
	return node
end

-- Declaration syntax for definition files: declare x: T, declare function f(...): R.
function TypeDeclarations.parseDeclare(p: Types.ParserState): Types.Node
	local declareTok = Cursor.expect(p, T.Name, "'declare'")
	if Cursor.at(p, T.Function) then
		local functionTok = Cursor.advance(p)
		local firstName = Cursor.expect(p, T.Name, "declared function name")
		local name = firstName.value :: string
		while Cursor.at(p, T.Dot) do
			Cursor.advance(p)
			local partTok = Cursor.expect(p, T.Name, "name after '.'")
			name ..= "." .. (partTok.value :: string)
		end
		if Cursor.at(p, T.Colon) then
			Cursor.advance(p)
			local methodTok = Cursor.expect(p, T.Name, "method name after ':'")
			name ..= ":" .. (methodTok.value :: string)
		end
		local openGenericsTok: Types.Token? = nil
		local closeGenericsTok: Types.Token? = nil
		local generics: { Types.Node }? = nil
		if Cursor.at(p, T.Lt) then
			openGenericsTok = Cursor.cur(p)
			generics = p.ops.parseGenerics(p)
			closeGenericsTok = p.prev
		end
		local openTok = Cursor.expect(p, T.LParen, "'(' after declared function name")
		local parameters: { Types.Node } = {}
		local isVararg = false
		local storeCst = p.storeCstData
		local commas: { Types.Position }? = nil
		while not Cursor.at(p, T.RParen) do
			if Cursor.at(p, T.Eof) then
				Factory.fail(p, "expected ')' to close declared function parameters", Cursor.cur(p))
			end
			local tok = Cursor.cur(p)
			if tok.kind == T.DotDotDot then
				Cursor.advance(p)
				isVararg = true
				local ty = nil
				if Cursor.eat(p, T.Colon) then
					ty = p.ops.parseType(p)
				end
				parameters[#parameters + 1] = Factory.node(p, E.TypeParams.Variadic, tok, {
					name = "...",
					type_ = ty,
				})
			else
				local nameTok = Cursor.expect(p, T.Name, "declared parameter name")
				local ty = nil
				if Cursor.eat(p, T.Colon) then
					ty = p.ops.parseType(p)
				end
				parameters[#parameters + 1] = Factory.node(p, E.TypeParams.Parameter, nameTok, {
					name = nameTok.value,
					type_ = ty,
					isVararg = false,
				})
			end
			local commaTok = Cursor.eat(p, T.Comma)
			if commaTok then
				if storeCst then
					local list = commas
					if not list then
						list = {}
						commas = list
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
		local closeTok = Cursor.expect(p, T.RParen, "')' to close declared function parameters")
		local returns: Types.Node? = nil
		local returnColonTok = Cursor.eat(p, T.Colon)
		if returnColonTok then
			returns = p.ops.parseType(p)
		end
		local node = Factory.node(p, E.Statements.Declare, declareTok, {
			name = name,
			isFunction = true,
			parameters = parameters,
			isVararg = isVararg,
			generics = generics,
			type_ = returns,
		})
		if storeCst then
			Cst.setPosition(p, node, "keywordPosition", declareTok)
			Cst.setPosition(p, node, "functionKeywordPosition", functionTok)
			Cst.setPosition(p, node, "openGenericsPosition", openGenericsTok)
			Cst.setPosition(p, node, "closeGenericsPosition", closeGenericsTok)
			Cst.setPosition(p, node, "openPosition", openTok)
			Cst.setPosition(p, node, "closePosition", closeTok)
			Cst.setPosition(p, node, "returnColonPosition", returnColonTok)
			local cst = node.cst or {}
			node.cst = cst
			cst.commaPositions = commas or {}
		end
		return node
	end

	local nameTok = Cursor.expect(p, T.Name, "declared name")
	local name = nameTok.value :: string
	while Cursor.at(p, T.Dot) do
		Cursor.advance(p)
		local partTok = Cursor.expect(p, T.Name, "name after '.'")
		name ..= "." .. (partTok.value :: string)
	end
	local colonTok = Cursor.expect(p, T.Colon, "':' after declared name")
	local ty = p.ops.parseType(p)
	local node = Factory.node(p, E.Statements.Declare, declareTok, {
		name = name,
		isFunction = false,
		type_ = ty,
	})
	if p.storeCstData then
		Cst.setPosition(p, node, "keywordPosition", declareTok)
		Cst.setPosition(p, node, "colonPosition", colonTok)
	end
	return node
end

return TypeDeclarations
