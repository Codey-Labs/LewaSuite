--!native
--!optimize 2
-- Type expression parsing: unions, intersections, optionals, names, generics,
-- typeof, table types, function types, tuples, and variadic type packs.
local Shared = require(script.Parent.Parent.Types)
local T: Shared.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Shared.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Generics = require(script.Parent.Generics)
local TypeTable = require(script.Parent.TypeTable)
local TypeFunctions = require(script.Parent.TypeFunctions)
local Cst = require(script.Parent.Cst)

local Types = {}

function Types.canStart(kind: number): boolean
	return kind == T.Name
		or kind == T.Nil
		or kind == T.True
		or kind == T.False
		or kind == T.String
		or kind == T.LBrace
		or kind == T.LParen
		or kind == T.Lt
		or kind == T.DotDotDot
end

local parseOptional: (Shared.ParserState) -> Shared.Node

local function parseTypeArgs(p: Shared.ParserState): ({ Shared.Node }, Types.Token, Types.Token, { Shared.Position }?)
	local openTok = Cursor.expect(p, T.Lt, "'<' to start type arguments")
	local args: { Shared.Node } = {}
	local commas: { Shared.Position }? = nil
	while not Cursor.at(p, T.Gt) do
		if Cursor.at(p, T.Eof) then
			Factory.fail(p, "expected '>' to close type arguments", Cursor.cur(p))
		end
		local tok = Cursor.cur(p)
		if tok.kind == T.DotDotDot then
			Cursor.advance(p)
			local inner: Shared.Node? = nil
			if Types.canStart(Cursor.cur(p).kind) then
				inner = parseOptional(p)
			end
			args[#args + 1] = Factory.node(p, E.Types.Variadic, tok, { type_ = inner })
		else
			local arg = Types.parse(p)
			local dotsTok = Cursor.eat(p, T.DotDotDot)
			if dotsTok then
				-- Named type pack: U...
				arg = Factory.wrap(p, E.Types.Variadic, arg, { type_ = arg, suffix = true })
			end
			args[#args + 1] = arg
		end
		local commaTok = Cursor.eat(p, T.Comma)
		if commaTok then
			if p.storeCstData then
				local list = commas
				if not list then
					list = {}
					commas = list
				end
				list[#list + 1] = Cst.position(commaTok)
			end
			if Cursor.at(p, T.Gt) then
				break
			end
		else
			break
		end
	end
	local closeTok = Cursor.expect(p, T.Gt, "'>' to close type arguments")
	return args, openTok, closeTok, commas
end

local function parsePrimary(p: Shared.ParserState): Shared.Node
	p.typeCount += 1
	if p.typeCount > p.typeLengthLimit then
		Factory.fail(p, "type length limit exceeded", Cursor.cur(p))
	end
	local tok = Cursor.cur(p)
	local k = tok.kind
	if k == T.Name then
		Cursor.advance(p)
		local fullName = tok.value :: string
		while Cursor.at(p, T.Dot) do
			Cursor.advance(p)
			local partTok = Cursor.expect(p, T.Name, "type name after '.'")
			fullName ..= "." .. (partTok.value :: string)
		end
		if fullName == "typeof" and Cursor.at(p, T.LParen) then
			local openTok = Cursor.advance(p)
			local expression = p.ops.parseExpr(p, 0)
			local closeTok = Cursor.expect(p, T.RParen, "')' to close typeof")
			local node = Factory.node(p, E.Types.Typeof, tok, { expression = expression })
			if p.storeCstData then
				Cst.setPosition(p, node, "openPosition", openTok)
				Cst.setPosition(p, node, "closePosition", closeTok)
			end
			return node
		end
		local nameNode = Factory.node(p, E.Types.Name, tok, { name = fullName })
		if Cursor.at(p, T.Lt) then
			local args, openTok, closeTok, commas = parseTypeArgs(p)
			local generic = Factory.wrap(p, E.Types.Generic, nameNode, {
				base = nameNode,
				arguments = args,
			})
			if p.storeCstData then
				Cst.setPosition(p, generic, "openPosition", openTok)
				Cst.setPosition(p, generic, "closePosition", closeTok)
				local cst = generic.cst or {}
				generic.cst = cst
				cst.commaPositions = commas or {}
			end
			return generic
		end
		return nameNode
	elseif k == T.Nil then
		Cursor.advance(p)
		return Factory.node(p, E.Types.Name, tok, { name = "nil" })
	elseif k == T.True or k == T.False then
		Cursor.advance(p)
		return Factory.node(p, E.Types.BoolLiteral, tok, { value = k == T.True })
	elseif k == T.String then
		Cursor.advance(p)
		local node = Factory.node(p, E.Types.StringLiteral, tok, {
			value = tok.value,
			raw = tok.raw,
			quoteStyle = tok.quoteStyle,
			blockDepth = tok.blockDepth,
		})
		if p.storeCstData then
			Cst.setString(p, node, "sourceString", tok.raw)
			Cst.setString(p, node, "quoteStyle", tok.quoteStyle)
			Cst.setNumber(p, node, "blockDepth", tok.blockDepth)
		end
		return node
	elseif k == T.LBrace then
		return TypeTable.parse(p)
	elseif k == T.LParen then
		return TypeFunctions.parseParen(p, tok, nil)
	elseif k == T.Lt then
		local generics = Generics.parse(p)
		return TypeFunctions.parseParen(p, tok, generics)
	elseif k == T.DotDotDot then
		Cursor.advance(p)
		local inner: Shared.Node? = nil
		if Types.canStart(Cursor.cur(p).kind) then
			inner = parseOptional(p)
		end
		return Factory.node(p, E.Types.Variadic, tok, { type_ = inner })
	end
	Factory.fail(p, `expected type, got {Cursor.describe(tok)}`, tok)
end

parseOptional = function(p: Shared.ParserState): Shared.Node
	local ty = parsePrimary(p)
	while Cursor.at(p, T.Question) do
		local questionTok = Cursor.advance(p)
		ty = Factory.wrap(p, E.Types.Optional, ty, { type_ = ty })
		if p.storeCstData then
			Cst.setPosition(p, ty, "questionPosition", questionTok)
		end
	end
	return ty
end

local function parseIntersection(p: Shared.ParserState): Shared.Node
	local left = parseOptional(p)
	while Cursor.at(p, T.Amp) do
		local opTok = Cursor.advance(p)
		local right: Shared.Node = parseOptional(p)
		left = Factory.wrap(p, E.Types.Intersection, left, {
			left = left,
			right = right,
		})
		if p.storeCstData then
			Cst.setPosition(p, left, "opPosition", opTok)
			Cst.pushPosition(p, left, "separatorPositions", opTok)
		end
	end
	return left
end

function Types.parse(p: Shared.ParserState): Shared.Node
	Factory.enter(p)
	if Cursor.at(p, T.Pipe) then
		Cursor.advance(p)
	end
	local left = parseIntersection(p)
	while Cursor.at(p, T.Pipe) do
		local opTok = Cursor.advance(p)
		local right = parseIntersection(p)
		left = Factory.wrap(p, E.Types.Union, left, {
			left = left,
			right = right,
		})
		if p.storeCstData then
			Cst.setPosition(p, left, "opPosition", opTok)
			Cst.pushPosition(p, left, "separatorPositions", opTok)
		end
	end
	Factory.leave(p)
	return left
end

return Types
