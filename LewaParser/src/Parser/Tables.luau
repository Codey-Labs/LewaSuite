-- Table constructor parsing.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Cst = require(script.Parent.Cst)
local Expressions = require(script.Parent.Expressions)

local Tables = {}

function Tables.parseTable(p: Types.ParserState): Types.Node
	local startTok = Cursor.expect(p, T.LBrace, "'{' to start table")
	local items = {}
	local storeCst = p.storeCstData
	local separatorPositions: { Types.Position }? = nil
	while p.tokens[p.pos].kind ~= T.RBrace do
		if p.tokens[p.pos].kind == T.Eof then
			Factory.fail(p, "expected '}' to close table", p.tokens[p.pos])
		end
		local tok = p.tokens[p.pos]
		local item: Types.Node
		if tok.kind == T.LBracket then
			local openTok = tok
			p.prev = tok
			p.pos += 1
			local key = Expressions.parseExprOrError(p)
			local closeKeyTok = Cursor.expect(p, T.RBracket, "']' to close table key")
			local equalsTok = Cursor.expect(p, T.Eq, "'=' after table key")
			local value = Expressions.parseExprOrError(p)
			item = Factory.node(p, E.TableItems.Key, tok, {
				key = key,
				value = value,
			})
			if storeCst then
				Cst.setPosition(p, item, "openPosition", openTok)
				Cst.setPosition(p, item, "closePosition", closeKeyTok)
				Cst.setPosition(p, item, "equalsPosition", equalsTok)
			end
		elseif tok.kind == T.Name and Cursor.lookahead(p, 1).kind == T.Eq then
			p.prev = tok
			p.pos += 1
			local equalsTok = p.tokens[p.pos]
			p.prev = equalsTok
			p.pos += 1
			local value = Expressions.parseExprOrError(p)
			item = Factory.node(p, E.TableItems.NameKey, tok, {
				name = tok.value,
				value = value,
			})
			if storeCst then
				Cst.setPosition(p, item, "equalsPosition", equalsTok)
			end
		else
			local value = Expressions.parseExprOrError(p)
			item = Factory.wrap(p, E.TableItems.Value, value, {
				value = value,
			})
		end
		items[#items + 1] = item
		local sep = p.tokens[p.pos]
		if sep.kind == T.Comma or sep.kind == T.Semicolon then
			local sepTok = sep
			p.prev = sepTok
			p.pos += 1
			if storeCst then
				Cst.setString(p, item, "separator", if sep.kind == T.Comma then "," else ";")
				Cst.setPosition(p, item, "separatorPosition", sepTok)
				local list = separatorPositions
				if not list then
					list = {}
					separatorPositions = list
				end
				list[#list + 1] = Cst.position(sepTok)
			end
		elseif sep.kind ~= T.RBrace then
			Factory.fail(p, `expected ',' or '}}' in table, got {Cursor.describe(sep)}`, sep)
		end
	end
	local closeTok = Cursor.expect(p, T.RBrace, "'}' to close table")
	local node = Factory.node(p, E.Expressions.Table, startTok, { items = items })
	if storeCst then
		Cst.setPosition(p, node, "openPosition", startTok)
		Cst.setPosition(p, node, "closePosition", closeTok)
		local cst = node.cst or {}
		node.cst = cst
		cst.separatorPositions = separatorPositions or {}
	end
	return node
end

return Tables
