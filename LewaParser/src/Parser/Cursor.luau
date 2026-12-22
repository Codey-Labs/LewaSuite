-- Token cursor helpers.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local Factory = require(script.Parent.Factory)

local Cursor = {}

function Cursor.cur(p: Types.ParserState): Types.Token
	return p.tokens[p.pos]
end

-- Token at p.pos + offset. Offset 0 is the current token.
function Cursor.lookahead(p: Types.ParserState, offset: number): Types.Token
	return p.tokens[p.pos + offset]
end

function Cursor.advance(p: Types.ParserState): Types.Token
	local tok = p.tokens[p.pos]
	p.prev = tok
	p.pos += 1
	return tok
end

function Cursor.at(p: Types.ParserState, kind: number): boolean
	return p.tokens[p.pos].kind == kind
end

function Cursor.atAny(p: Types.ParserState, kinds: { number }): boolean
	local k = p.tokens[p.pos].kind
	for i = 1, #kinds do
		if k == kinds[i] then
			return true
		end
	end
	return false
end

function Cursor.atName(p: Types.ParserState, name: string): boolean
	local tok = p.tokens[p.pos]
	return tok.kind == T.Name and tok.value == name
end

function Cursor.eat(p: Types.ParserState, kind: number): Types.Token?
	if p.tokens[p.pos].kind == kind then
		return Cursor.advance(p)
	end
	return nil
end

function Cursor.describe(tok: Types.Token): string
	if tok.kind == T.Eof then
		return "end of file"
	end
	if tok.raw and tok.raw ~= "" then
		return `'{tok.raw}'`
	end
	return `'{T.Names[tok.kind]}'`
end

function Cursor.expect(p: Types.ParserState, kind: number, what: string?): Types.Token
	local tok = p.tokens[p.pos]
	if tok.kind == kind then
		return Cursor.advance(p)
	end
	Factory.fail(p, `expected {what or Cursor.describe({ kind = kind, raw = nil } :: Types.Token)}, got {Cursor.describe(tok)}`, tok)
end

-- Token kinds that can begin an expression. When a parser has custom prefix
-- syntax hooks, any token may begin an expression; the hooks decide.
function Cursor.canStartExpression(kind: number, p: Types.ParserState): boolean
	if p and p.prefixHooks and #p.prefixHooks > 0 then
		return true
	end
	return kind == T.Number
		or kind == T.String
		or kind == T.True
		or kind == T.False
		or kind == T.Nil
		or kind == T.DotDotDot
		or kind == T.Name
		or kind == T.LParen
		or kind == T.LBrace
		or kind == T.Function
		or kind == T.If
		or kind == T.InterpSimple
		or kind == T.InterpBegin
		or kind == T.Not
		or kind == T.Minus
		or kind == T.Hash
end

return Cursor
