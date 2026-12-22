--!native
--!optimize 2
-- Block and statement dispatch, with error recovery at statement boundaries.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Scopes = require(script.Parent.Scopes)

local Statements = {}

-- Parses statements until a block terminator. Does not create a scope.
function Statements.parseBlockNoScope(p: Types.ParserState): Types.Node
	local startTok = p.tokens[p.pos]
	local statements: { Types.Node } = {}
	p.depth += 1
	if p.depth > p.recursionLimit then
		Factory.fail(p, "recursion limit exceeded", p.tokens[p.pos])
	end
	while not p.aborted do
		local tok = p.tokens[p.pos]
		local k = tok.kind
		if k == T.Eof or k == T.End or k == T.Else or k == T.Elseif or k == T.Until then
			break
		end
		if k == T.Semicolon then
			p.prev = tok
			p.pos += 1
		else
			local node = p.ops.parseStatementSafe(p)
			if node then
				statements[#statements + 1] = node
			end
		end
	end
	p.depth -= 1
	local block = {
		kind = E.Statements.Block,
		statements = statements,
	}
	local last = p.prev
	if last and last.endIndex >= startTok.startIndex then
		block.startIndex = startTok.startIndex
		block.endIndex = last.endIndex
		block.location = {
			begin = { line = startTok.line, column = startTok.column },
			end_ = { line = last.endLine, column = last.endColumn },
		}
	else
		block.startIndex = startTok.startIndex
		block.endIndex = startTok.startIndex - 1
		block.location = {
			begin = { line = startTok.line, column = startTok.column },
			end_ = { line = startTok.line, column = startTok.column },
		}
	end
	return block
end

function Statements.parseBlock(p: Types.ParserState): Types.Node
	Scopes.push(p)
	local block = Statements.parseBlockNoScope(p)
	Scopes.pop(p)
	return block
end

function Statements.parseStatementSafe(p: Types.ParserState): Types.Node?
	local startTok = p.tokens[p.pos]
	local startPos = p.pos
	local savedDepth = p.depth
	local savedTypeCount = p.typeCount
	local savedFunctionDepth = p.functionDepth
	local savedLoopDepth = p.loopDepth
	p.typeCount = 0
	local ok, node = pcall(p.ops.parseStatement, p)
	if ok then
		return node
	end
	p.depth = savedDepth
	p.typeCount = savedTypeCount
	p.functionDepth = savedFunctionDepth
	p.loopDepth = savedLoopDepth
	if type(node) == "table" and node.__lewa then
		return p.ops.recoverStatement(p, startTok, startPos, node)
	end
	error(node, 0)
end

local continueBlockers: { [number]: boolean } = {
	[T.Eq] = true,
	[T.Comma] = true,
	[T.Dot] = true,
	[T.LBracket] = true,
	[T.LParen] = true,
	[T.Colon] = true,
	[T.String] = true,
	[T.LBrace] = true,
	[T.InterpSimple] = true,
	[T.InterpBegin] = true,
	[T.PlusEq] = true,
	[T.MinusEq] = true,
	[T.StarEq] = true,
	[T.SlashEq] = true,
	[T.DoubleSlashEq] = true,
	[T.PercentEq] = true,
	[T.CaretEq] = true,
	[T.DotDotEq] = true,
}

local function parseStatement(p: Types.ParserState): Types.Node
	local hooks = p.statementHooks
	for i = 1, #hooks do
		local node = hooks[i](p)
		if node then
			return node
		end
	end
	local tok = p.tokens[p.pos]
	local k = tok.kind
	if k == T.Local then
		return p.ops.parseLocal(p, nil, nil)
	elseif k == T.Function then
		return p.ops.parseFunctionStatement(p, nil, nil)
	elseif k == T.If then
		return p.ops.parseIfStatement(p)
	elseif k == T.While then
		return p.ops.parseWhile(p)
	elseif k == T.Repeat then
		return p.ops.parseRepeat(p)
	elseif k == T.For then
		return p.ops.parseFor(p)
	elseif k == T.Do then
		return p.ops.parseDo(p)
	elseif k == T.Return then
		return p.ops.parseReturn(p)
	elseif k == T.Break then
		Cursor.advance(p)
		return Factory.node(p, E.Statements.Break, tok, {})
	elseif k == T.At then
		local attributes, details = p.ops.parseAttributes(p)
		if Cursor.at(p, T.Function) then
			return p.ops.parseFunctionStatement(p, attributes, details)
		elseif Cursor.at(p, T.Local) and Cursor.lookahead(p, 1).kind == T.Function then
			return p.ops.parseLocal(p, attributes, details)
		elseif Cursor.atName(p, "const") and Cursor.lookahead(p, 1).kind == T.Function then
			return p.ops.parseConst(p, attributes, details)
		elseif Cursor.atName(p, "export") then
			local nextTok = Cursor.lookahead(p, 1)
			if nextTok.kind == T.Function
				or nextTok.kind == T.Local
				or (nextTok.kind == T.Name and nextTok.value == "const")
			then
				return p.ops.parseExportValue(p, attributes, details)
			end
		end
		Factory.fail(p, "expected 'function' after attribute", Cursor.cur(p))
	elseif k == T.LParen then
		-- Calls that start with a parenthesized expression: (f or g)()
		return p.ops.parseExprStatement(p)
	elseif k == T.Name then
		if tok.value == "const" then
			local nextTok = Cursor.lookahead(p, 1)
			if nextTok.kind == T.Name or nextTok.kind == T.Function then
				return p.ops.parseConst(p, nil, nil)
			end
		end
		if tok.value == "continue" then
			local nextTok = Cursor.lookahead(p, 1)
			if not continueBlockers[nextTok.kind] then
				Cursor.advance(p)
				return Factory.node(p, E.Statements.Continue, tok, {})
			end
		end
		if tok.value == "export" then
			local nextTok = Cursor.lookahead(p, 1)
			if nextTok.kind == T.Local
				or nextTok.kind == T.Function
				or (nextTok.kind == T.Name and nextTok.value == "const")
			then
				return p.ops.parseExportValue(p, nil, nil)
			end
		end
		if p.allowDeclarationSyntax and tok.value == "declare" then
			return p.ops.parseDeclare(p)
		end
		if p.ops.looksLikeTypeDeclaration(p) then
			return p.ops.parseTypeDeclaration(p, false)
		end
		if p.ops.looksLikeExportType(p) then
			return p.ops.parseTypeDeclaration(p, true)
		end
		return p.ops.parseExprStatement(p)
	end
	Factory.fail(p, `unexpected {Cursor.describe(tok)}`, tok)
end

-- Builds the statement parser entry point from the sub-module functions.
function Statements.attach(p: Types.ParserState, modules: { [string]: { [string]: (Types.ParserState, ...Types.NodeValue) -> Types.NodeValue } }): ()
	p.ops.parseStatement = parseStatement
	p.ops.parseBlock = Statements.parseBlock
	p.ops.parseBlockNoScope = Statements.parseBlockNoScope
	p.ops.parseStatementSafe = Statements.parseStatementSafe
	p.ops.parseLocal = modules.Declarations.parseLocal
	p.ops.parseConst = modules.Declarations.parseConst
	p.ops.parseExportValue = modules.Declarations.parseExportValue
	p.ops.parseFunctionStatement = modules.Declarations.parseFunctionStatement
	p.ops.parseAttributes = modules.Attributes.parse
	p.ops.parseIfStatement = modules.ControlFlow.parseIfStatement
	p.ops.parseWhile = modules.ControlFlow.parseWhile
	p.ops.parseRepeat = modules.ControlFlow.parseRepeat
	p.ops.parseDo = modules.ControlFlow.parseDo
	p.ops.parseReturn = modules.ControlFlow.parseReturn
	p.ops.parseFor = modules.Loops.parseFor
	p.ops.parseTypeDeclaration = modules.TypeDeclarations.parse
	p.ops.looksLikeTypeDeclaration = modules.TypeDeclarations.looksLikeTypeDeclaration
	p.ops.looksLikeExportType = modules.TypeDeclarations.looksLikeExportType
	p.ops.parseExprStatement = modules.Assignments.parseExprStatement
end

return Statements
