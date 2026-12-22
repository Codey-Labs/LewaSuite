--!native
--!optimize 2
-- Turns a failed statement parse into an error record plus an Error node, and
-- moves the cursor to a safe point for the next statement.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)

local ErrorRecovery = {}

local function isBlockEnd(kind: number): boolean
	return kind == T.End or kind == T.Else or kind == T.Elseif or kind == T.Until or kind == T.Eof
end

function ErrorRecovery.recover(p: Types.ParserState, startTok: Types.Token, startPos: number, info: Types.ParseFailure): Types.Node
	local errTok = info.token or p.tokens[p.pos]
	Factory.recordError(p, info.message, errTok, info.hint, "ParseError")

	-- Make sure the cursor is inside the failed range.
	if p.pos < startPos then
		p.pos = startPos
	end

	local endTok = errTok
	if p.aborted then
		-- Error limit reached: skip the rest of the file.
		while p.tokens[p.pos] and p.tokens[p.pos].kind ~= T.Eof do
			p.prev = p.tokens[p.pos]
			p.pos += 1
		end
		if p.tokens[p.pos] and p.tokens[p.pos].kind == T.Eof then
			p.prev = p.tokens[p.pos]
		end
		if p.prev then
			endTok = p.prev
		end
	else
		-- Skip the rest of the line where the statement started. Tokens on later
		-- lines are left for the next statement, so one broken line does not hide
		-- the statements that follow it.
		local stopLine = startTok.line
		local skipInlineForEnd = startTok.kind == T.For
		local sawForDo = false
		while true do
			local tok = p.tokens[p.pos]
			local kind = tok.kind
			if kind == T.Eof or tok.line > stopLine then
				break
			end
			if skipInlineForEnd then
				if kind == T.Do then
					sawForDo = true
				elseif kind == T.End and sawForDo then
					-- An inline `end` closes the failed `for` header on this line.
					p.prev = tok
					p.pos += 1
					break
				end
			end
			if isBlockEnd(kind) then
				break
			end
			p.prev = tok
			p.pos += 1
			if tok.kind == T.Semicolon then
				break
			end
		end
		endTok = p.prev or errTok
	end

	-- Build the Error statement node covering the skipped tokens.
	local node: Types.Node = {
		kind = E.Statements.Error,
		message = info.message,
		hint = info.hint,
		kindLabel = "StatError",
	}
	if info.partial then
		node.statements = { info.partial }
		if info.partial.expressions and #info.partial.expressions > 0 then
			node.expressions = info.partial.expressions
		end
	end
	if p.prev and p.prev.endIndex >= startTok.startIndex then
		node.startIndex = startTok.startIndex
		node.endIndex = endTok.endIndex
		node.location = {
			begin = { line = startTok.line, column = startTok.column },
			end_ = { line = endTok.endLine, column = endTok.endColumn },
		}
	else
		node.startIndex = startTok.startIndex
		node.endIndex = startTok.startIndex - 1
		node.location = {
			begin = { line = startTok.line, column = startTok.column },
			end_ = { line = startTok.line, column = startTok.column },
		}
	end
	return node
end

return ErrorRecovery
