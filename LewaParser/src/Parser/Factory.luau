--!native
--!optimize 2
-- Node construction helpers. Every node has kind, location, startIndex, and
-- endIndex. Indexes are 1-based byte positions and both ends are inclusive.
local Types = require(script.Parent.Parent.Types)

local Factory = {}

function Factory.tokenLocation(tok: Types.Token): Types.Location
	return {
		begin = { line = tok.line, column = tok.column },
		end_ = { line = tok.endLine, column = tok.endColumn },
	}
end

function Factory.finish(p: Types.ParserState, node: Types.Node, firstTok: Types.Token): Types.Node
	local lastTok = p.prev
	if not lastTok or lastTok.endIndex < firstTok.startIndex then
		-- Zero-width node at the first token.
		node.startIndex = firstTok.startIndex
		node.endIndex = firstTok.startIndex - 1
		node.location = {
			begin = { line = firstTok.line, column = firstTok.column },
			end_ = { line = firstTok.line, column = firstTok.column },
		}
	else
		node.startIndex = firstTok.startIndex
		node.endIndex = lastTok.endIndex
		node.location = {
			begin = { line = firstTok.line, column = firstTok.column },
			end_ = { line = lastTok.endLine, column = lastTok.endColumn },
		}
	end
	return node
end

function Factory.node(p: Types.ParserState, kind: Types.Symbol, firstTok: Types.Token, fields: { [string]: Types.NodeValue }?): Types.Node
	local node = fields or {}
	node.kind = kind
	local lastTok = p.prev
	node.startIndex = firstTok.startIndex
	if not lastTok or lastTok.endIndex < firstTok.startIndex then
		node.endIndex = firstTok.startIndex - 1
		node.location = {
			begin = { line = firstTok.line, column = firstTok.column },
			end_ = { line = firstTok.line, column = firstTok.column },
		}
	else
		node.endIndex = lastTok.endIndex
		node.location = {
			begin = { line = firstTok.line, column = firstTok.column },
			end_ = { line = lastTok.endLine, column = lastTok.endColumn },
		}
	end
	return node
end

-- Wraps an existing node. The new node starts where firstNode starts and ends
-- at the last consumed token.
function Factory.wrap(p: Types.ParserState, kind: Types.Symbol, firstNode: Types.Node, fields: { [string]: Types.NodeValue }?): Types.Node
	local node = fields or {}
	node.kind = kind
	node.startIndex = firstNode.startIndex
	local lastTok = p.prev
	local endIndex = firstNode.endIndex
	local endPos = firstNode.location.end_
	if lastTok and lastTok.endIndex > endIndex then
		endIndex = lastTok.endIndex
		endPos = { line = lastTok.endLine, column = lastTok.endColumn }
	end
	node.endIndex = endIndex
	-- Position tables are immutable in the parser, so boundary positions can be
	-- shared with the wrapped node to avoid extra allocations.
	node.location = {
		begin = firstNode.location.begin,
		end_ = endPos,
	}
	return node
end

-- Raises a parse error. Statement parsing catches it for recovery.
function Factory.fail(p: Types.ParserState, message: string, tok: Types.Token?, hint: string?): ()
	error({
		__lewa = true,
		message = message,
		hint = hint,
		token = tok or p.tokens[p.pos],
	}, 0)
end

function Factory.errorLocation(tok: Types.Token): Types.Location
	return {
		begin = { line = tok.line, column = tok.column },
		end_ = { line = tok.endLine, column = tok.endColumn },
	}
end

-- Recursion tracking. Call enter on entry and leave on normal return.
-- On failure the statement recovery resets the depth counter.
function Factory.enter(p: Types.ParserState): ()
	p.depth += 1
	if p.depth > p.recursionLimit then
		error({
			__lewa = true,
			message = "recursion limit exceeded",
			hint = nil,
			token = p.tokens[p.pos],
		}, 0)
	end
end

function Factory.leave(p: Types.ParserState): ()
	p.depth -= 1
end

-- Records a recoverable error and enforces the error limit.
function Factory.recordError(
	p: Types.ParserState,
	message: string,
	tok: Types.Token?,
	hint: string?,
	kind: string?
): Types.ErrorRecord?
	if #p.errors >= p.errorLimit then
		p.aborted = true
		return nil
	end
	local target = tok or p.tokens[p.pos]
	local record: Types.ErrorRecord = {
		message = message,
		hint = hint,
		location = Factory.tokenLocation(target),
		kind = kind or "ParseError",
	}
	p.errors[#p.errors + 1] = record
	if #p.errors >= p.errorLimit then
		p.aborted = true
	end
	return record
end

return Factory
