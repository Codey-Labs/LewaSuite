--!native
--!optimize 2
-- Expression parsing: precedence, unary operators, and type casts.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Cst = require(script.Parent.Cst)

local Expressions = {}

local binaryPrec: { [number]: number } = {
	[T.Or] = 1,
	[T.And] = 2,
	[T.Lt] = 3,
	[T.Le] = 3,
	[T.Gt] = 3,
	[T.Ge] = 3,
	[T.NotEq] = 3,
	[T.EqEq] = 3,
	[T.DotDot] = 4,
	[T.Plus] = 5,
	[T.Minus] = 5,
	[T.Star] = 6,
	[T.Slash] = 6,
	[T.DoubleSlash] = 6,
	[T.Percent] = 6,
	[T.Caret] = 8,
}

local binaryOp: { [number]: Types.Symbol } = {
	[T.Or] = E.BinaryOps.Or,
	[T.And] = E.BinaryOps.And,
	[T.Lt] = E.BinaryOps.Lt,
	[T.Le] = E.BinaryOps.Le,
	[T.Gt] = E.BinaryOps.Gt,
	[T.Ge] = E.BinaryOps.Ge,
	[T.NotEq] = E.BinaryOps.Ne,
	[T.EqEq] = E.BinaryOps.Eq,
	[T.DotDot] = E.BinaryOps.Concat,
	[T.Plus] = E.BinaryOps.Add,
	[T.Minus] = E.BinaryOps.Sub,
	[T.Star] = E.BinaryOps.Mul,
	[T.Slash] = E.BinaryOps.Div,
	[T.DoubleSlash] = E.BinaryOps.IntDiv,
	[T.Percent] = E.BinaryOps.Mod,
	[T.Caret] = E.BinaryOps.Pow,
}

local rightAssoc: { [number]: boolean } = {
	[T.DotDot] = true,
	[T.Caret] = true,
}

local unaryOp: { [number]: Types.Symbol } = {
	[T.Not] = E.UnaryOps.Not,
	[T.Minus] = E.UnaryOps.Negate,
	[T.Hash] = E.UnaryOps.Length,
}

Expressions.binaryPrec = binaryPrec
Expressions.binaryOp = binaryOp

local function applyCasts(p, expr)
	while p.tokens[p.pos].kind == T.DoubleColon do
		local opTok = p.tokens[p.pos]
		p.prev = opTok
		p.pos += 1
		local typeNode = p.ops.parseType(p)
		expr = Factory.wrap(p, E.Expressions.TypeCast, expr, {
			expression = expr,
			type_ = typeNode,
		})
		if p.storeCstData then
			Cst.setPosition(p, expr, "opPosition", opTok)
			Cst.pushPosition(p, expr, "opPositions", opTok)
		end
	end
	return expr
end

function Expressions.parseUnary(p: Types.ParserState): Types.Node
	p.depth += 1
	if p.depth > p.recursionLimit then
		Factory.fail(p, "recursion limit exceeded", p.tokens[p.pos])
	end
	local tok = p.tokens[p.pos]
	local op = unaryOp[tok.kind]
	if op then
		p.prev = tok
		p.pos += 1
		local operand = Expressions.parseUnary(p)
		local node = Factory.node(p, E.Expressions.Unary, tok, {
			op = op,
			operand = operand,
		})
		if p.storeCstData then
			Cst.setPosition(p, node, "opPosition", tok)
		end
		p.depth -= 1
		return applyCasts(p, node)
	end
	local expr = Expressions.parsePower(p)
	local result = applyCasts(p, expr)
	p.depth -= 1
	return result
end

function Expressions.parsePower(p: Types.ParserState): Types.Node
	local expr = p.ops.parsePrefix(p)
	local tok = p.tokens[p.pos]
	if tok.kind == T.Caret then
		p.prev = tok
		p.pos += 1
		local right = Expressions.parseUnary(p)
		expr = Factory.wrap(p, E.Expressions.Binary, expr, {
			op = E.BinaryOps.Pow,
			left = expr,
			right = right,
		})
		if p.storeCstData then
			Cst.setPosition(p, expr, "opPosition", tok)
		end
	end
	return expr
end

function Expressions.parseExpr(p: Types.ParserState, minPrec: number?): Types.Node
	p.depth += 1
	if p.depth > p.recursionLimit then
		Factory.fail(p, "recursion limit exceeded", p.tokens[p.pos])
	end
	local min = minPrec or 0
	local left = Expressions.parseUnary(p)
	while true do
		local tok = p.tokens[p.pos]
		local prec = binaryPrec[tok.kind]
		if not prec or prec < min then
			break
		end
		p.prev = tok
		p.pos += 1
		local rightMin = if rightAssoc[tok.kind] then prec else prec + 1
		local right = Expressions.parseExpr(p, rightMin)
		left = Factory.wrap(p, E.Expressions.Binary, left, {
			op = binaryOp[tok.kind],
			left = left,
			right = right,
		})
		if p.storeCstData then
			Cst.setPosition(p, left, "opPosition", tok)
		end
	end
	p.depth -= 1
	return left
end

-- Parses a comma-separated expression list with CST comma positions.
function Expressions.parseExprListWithCst(p: Types.ParserState): ({ Types.Node }, { Types.Position })
	local values = {}
	local commas: { Types.Position } = {}
	values[1] = Expressions.parseExpr(p, 0)
	while p.tokens[p.pos].kind == T.Comma do
		local commaTok = p.tokens[p.pos]
		p.prev = commaTok
		p.pos += 1
		commas[#commas + 1] = Cst.position(commaTok)
		values[#values + 1] = Expressions.parseExpr(p, 0)
	end
	return values, commas
end

-- Parses a comma-separated expression list. Caller checks for emptiness.
function Expressions.parseExprList(p: Types.ParserState): { Types.Node }
	local values = {}
	values[1] = Expressions.parseExpr(p, 0)
	while p.tokens[p.pos].kind == T.Comma do
		local commaTok = p.tokens[p.pos]
		p.prev = commaTok
		p.pos += 1
		values[#values + 1] = Expressions.parseExpr(p, 0)
	end
	return values
end

-- Skips tokens until a safe delimiter at bracket depth 0.
local function skipToDelimiter(p: Types.ParserState): ()
	local depth = 0
	while true do
		local tok = Cursor.cur(p)
		local k = tok.kind
		if k == T.Eof then
			break
		end
		if depth == 0 then
			if k == T.Comma
				or k == T.Semicolon
				or k == T.RParen
				or k == T.RBracket
				or k == T.RBrace
				or k == T.End
				or k == T.Else
				or k == T.Elseif
				or k == T.Until
			then
				break
			end
		end
		if k == T.LParen or k == T.LBracket or k == T.LBrace then
			depth += 1
		elseif k == T.RParen or k == T.RBracket or k == T.RBrace then
			if depth == 0 then
				break
			end
			depth -= 1
		end
		Cursor.advance(p)
	end
end

-- Parses one expression. On failure, records the error and returns an
-- Expressions.Error node that spans the skipped tokens.
function Expressions.parseExprOrError(p: Types.ParserState): Types.Node
	local startTok = Cursor.cur(p)
	local startPos = p.pos
	local savedDepth = p.depth
	local savedTypeCount = p.typeCount
	local ok, result = pcall(Expressions.parseExpr, p, 0)
	if ok then
		return result
	end
	p.depth = savedDepth
	p.typeCount = savedTypeCount
	if not (type(result) == "table" and result.__lewa) then
		error(result, 0)
	end
	if p.pos == startPos or p.pos > startPos then
		skipToDelimiter(p)
	end
	local failure = result :: Types.ParseFailure
	Factory.recordError(p, failure.message, failure.token or startTok, failure.hint, "ParseError")
	local node = Factory.node(p, E.Expressions.Error, startTok, {
		message = failure.message,
		hint = failure.hint,
		kindLabel = "ExprError",
		expressions = {},
	})
	return node
end

return Expressions
