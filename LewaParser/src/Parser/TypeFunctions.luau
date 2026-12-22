-- Parenthesized types, tuples, and function types:
--   (A)            -> parenthesized type
--   (A, B)         -> tuple (type pack)
--   (a: A) -> B    -> function type
--   <T>(A) -> B    -> generic function type
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Cst = require(script.Parent.Cst)

local TypeFunctions = {}

type Entry = {
	named: boolean?,
	nameTok: Types.Token?,
	typeNode: Types.Node?,
	variadic: boolean?,
	dotsTok: Types.Token?,
}

local function parameterNode(nameTok: Types.Token?, typeNode: Types.Node?, isVararg: boolean): Types.Node
	local fields: { [string]: Types.NodeValue } = {
		kind = E.TypeParams.Parameter,
		name = if nameTok then (nameTok.value :: string) else nil,
		type_ = typeNode,
		isVararg = isVararg,
	}
	if nameTok then
		fields.startIndex = nameTok.startIndex
		fields.endIndex = if typeNode then typeNode.endIndex else nameTok.endIndex
		fields.location = {
			begin = { line = nameTok.line, column = nameTok.column },
			end_ = if typeNode
					then { line = typeNode.location.end_.line, column = typeNode.location.end_.column }
					else { line = nameTok.endLine, column = nameTok.endColumn },
		} :: Types.Location
	else
		local node = typeNode :: Types.Node
		fields.startIndex = node.startIndex
		fields.endIndex = node.endIndex
		fields.location = node.location
	end
	return fields :: Types.Node
end

local function variadicParamNode(dotsTok: Types.Token, typeNode: Types.Node?): Types.Node
	local lastNode: Types.Node? = typeNode
	return {
		kind = E.TypeParams.Variadic,
		name = "...",
		type_ = typeNode,
		startIndex = dotsTok.startIndex,
		endIndex = if lastNode then lastNode.endIndex else dotsTok.endIndex,
		location = {
			begin = { line = dotsTok.line, column = dotsTok.column },
			end_ = if lastNode
					then { line = lastNode.location.end_.line, column = lastNode.location.end_.column }
					else { line = dotsTok.endLine, column = dotsTok.endColumn },
		},
	} :: Types.Node
end

-- `startTok` is the '(' token or the '<' token when generics are present.
function TypeFunctions.parseParen(p: Types.ParserState, startTok: Types.Token, generics: { Types.Node }?): Types.Node
	local openTok = Cursor.expect(p, T.LParen, "'(' to start type list")
	-- entries: { named = bool, nameTok = token?, typeNode = type?, variadic = bool, dotsTok = token? }
	local entries: { Entry } = {}
	local storeCst = p.storeCstData
	local commaPositions: { Types.Position }? = nil
	while p.tokens[p.pos].kind ~= T.RParen do
		if Cursor.at(p, T.Eof) then
			Factory.fail(p, "expected ')' to close type list", Cursor.cur(p))
		end
		local tok = Cursor.cur(p)
		if tok.kind == T.DotDotDot then
			Cursor.advance(p)
			local typeNode = nil
			local nextKind = Cursor.cur(p).kind
			if nextKind ~= T.Comma and nextKind ~= T.RParen then
				if Cursor.eat(p, T.Colon) then
					typeNode = p.ops.parseType(p)
				else
					typeNode = p.ops.parseType(p)
				end
			end
			entries[#entries + 1] = { variadic = true, dotsTok = tok, typeNode = typeNode }
		elseif tok.kind == T.Name and Cursor.lookahead(p, 1).kind == T.Colon then
			Cursor.advance(p)
			Cursor.advance(p)
			local typeNode = p.ops.parseType(p)
			entries[#entries + 1] = { named = true, nameTok = tok, typeNode = typeNode }
		else
			local typeNode = p.ops.parseType(p)
			local dotsTok = Cursor.eat(p, T.DotDotDot)
			if dotsTok then
				-- Named type pack inside a tuple or parameter list: U...
				typeNode = Factory.wrap(p, E.Types.Variadic, typeNode, { type_ = typeNode, suffix = true })
			end
			entries[#entries + 1] = { named = false, typeNode = typeNode }
		end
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
	local closeTok = Cursor.expect(p, T.RParen, "')' to close type list")

	if Cursor.at(p, T.Arrow) then
		local arrowTok = Cursor.advance(p)
		local returns = p.ops.parseType(p)
		local parameters: { Types.Node } = {}
		for i = 1, #entries do
			local entry = entries[i]
			if entry.variadic then
				parameters[#parameters + 1] = variadicParamNode(entry.dotsTok :: Types.Token, entry.typeNode)
			elseif entry.named then
				parameters[#parameters + 1] = parameterNode(entry.nameTok, entry.typeNode, false)
			else
				parameters[#parameters + 1] = parameterNode(nil, entry.typeNode, false)
			end
		end
		local node = Factory.node(p, E.Types.Function, startTok, {
			parameters = parameters,
			returns = returns,
			generics = generics,
		})
		if storeCst then
			Cst.setPosition(p, node, "openPosition", openTok)
			Cst.setPosition(p, node, "closePosition", closeTok)
			Cst.setPosition(p, node, "arrowPosition", arrowTok)
			local cst = node.cst or {}
			node.cst = cst
			cst.commaPositions = commaPositions or {}
		end
		return node
	end

	if generics then
		Factory.fail(p, "expected '->' after generic type parameters", Cursor.cur(p))
	end
	for i = 1, #entries do
		if entries[i].named then
			Factory.fail(p, "expected '->' after named type parameters", Cursor.cur(p))
		end
	end

	local items: { Types.Node? } = {}
	for i = 1, #entries do
		local entry = entries[i]
		if entry.variadic then
			items[#items + 1] = variadicParamNode(entry.dotsTok :: Types.Token, entry.typeNode)
		else
			items[#items + 1] = entry.typeNode
		end
	end
	local node: Types.Node
	if #items == 1 and not entries[1].variadic then
		node = Factory.node(p, E.Types.Parentheses, startTok, { type_ = items[1] })
	else
		node = Factory.node(p, E.Types.Tuple, startTok, { items = items })
	end
	if storeCst then
		Cst.setPosition(p, node, "openPosition", openTok)
		Cst.setPosition(p, node, "closePosition", closeTok)
		local cst = node.cst or {}
		node.cst = cst
		cst.commaPositions = commaPositions or {}
	end
	return node
end

return TypeFunctions
