-- Table type syntax: { a: number, [string]: any, number }.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Cst = require(script.Parent.Cst)

local TypeTable = {}

function TypeTable.parse(p: Types.ParserState): Types.Node
	local startTok = Cursor.expect(p, T.LBrace, "'{' to start table type")
	local fields = {}
	local storeCst = p.storeCstData
	local separatorPositions: { Types.Position }? = nil
	while p.tokens[p.pos].kind ~= T.RBrace do
		if p.tokens[p.pos].kind == T.Eof then
			Factory.fail(p, "expected '}' to close table type", p.tokens[p.pos])
		end
		local tok = p.tokens[p.pos]
		local field: Types.Node
		if tok.kind == T.LBracket then
			local openTok = tok
			p.prev = tok
			p.pos += 1
			local keyType = p.ops.parseType(p)
			local closeBracketTok = Cursor.expect(p, T.RBracket, "']' to close table type key")
			local colonTok = Cursor.expect(p, T.Colon, "':' after table type key")
			local valueType = p.ops.parseType(p)
			field = Factory.node(p, E.TypeFields.Key, tok, {
				key = keyType,
				value = valueType,
			})
			if storeCst then
				Cst.setPosition(p, field, "openPosition", openTok)
				Cst.setPosition(p, field, "closePosition", closeBracketTok)
				Cst.setPosition(p, field, "colonPosition", colonTok)
			end
		elseif tok.kind == T.Name and Cursor.lookahead(p, 1).kind == T.Colon then
			p.prev = tok
			p.pos += 1
			local colonTok = p.tokens[p.pos]
			p.prev = colonTok
			p.pos += 1
			local valueType = p.ops.parseType(p)
			field = Factory.node(p, E.TypeFields.Property, tok, {
				name = tok.value,
				type_ = valueType,
			})
			if storeCst then
				Cst.setPosition(p, field, "colonPosition", colonTok)
			end
		else
			local valueType = p.ops.parseType(p)
			field = Factory.wrap(p, E.TypeFields.Value, valueType, {
				type_ = valueType,
			})
		end
		fields[#fields + 1] = field
		local sep = p.tokens[p.pos]
		if sep.kind == T.Comma or sep.kind == T.Semicolon then
			local sepTok = sep
			p.prev = sepTok
			p.pos += 1
			if storeCst then
				Cst.setString(p, field, "separator", if sep.kind == T.Comma then "," else ";")
				Cst.setPosition(p, field, "separatorPosition", sepTok)
				local list = separatorPositions
				if not list then
					list = {}
					separatorPositions = list
				end
				list[#list + 1] = Cst.position(sepTok)
			end
		elseif sep.kind ~= T.RBrace then
			Factory.fail(p, `expected ',' or '}}' in table type, got {Cursor.describe(sep)}`, sep)
		end
	end
	local closeTok = Cursor.expect(p, T.RBrace, "'}' to close table type")
	local node = Factory.node(p, E.Types.Table, startTok, { fields = fields })
	if storeCst then
		Cst.setPosition(p, node, "openPosition", startTok)
		Cst.setPosition(p, node, "closePosition", closeTok)
		local cst = node.cst or {}
		node.cst = cst
		cst.separatorPositions = separatorPositions or {}
	end
	return node
end

return TypeTable
