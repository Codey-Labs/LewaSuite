--!native
--!optimize 2
-- Helpers that store concrete syntax positions on nodes when
-- options.storeCstData is true. Positions are 0-based line and column.
local Types = require(script.Parent.Parent.Types)

local Cst = {}

function Cst.position(tok: Types.Token): Types.Position
	return { line = tok.line, column = tok.column }
end

function Cst.setPosition(p: Types.ParserState, node: Types.Node, field: string, tok: Types.Token?): ()
	if not p.storeCstData or not tok then
		return
	end
	local cst = node.cst
	if not cst then
		cst = {}
		node.cst = cst
	end
	cst[field] = { line = tok.line, column = tok.column }
end

function Cst.setString(p: Types.ParserState, node: Types.Node, field: string, value: string?): ()
	if not p.storeCstData or value == nil then
		return
	end
	local cst = node.cst
	if not cst then
		cst = {}
		node.cst = cst
	end
	cst[field] = value
end

function Cst.setNumber(p: Types.ParserState, node: Types.Node, field: string, value: number?): ()
	if not p.storeCstData or value == nil then
		return
	end
	local cst = node.cst
	if not cst then
		cst = {}
		node.cst = cst
	end
	cst[field] = value
end

function Cst.setBool(p: Types.ParserState, node: Types.Node, field: string, value: boolean?): ()
	if not p.storeCstData or value == nil then
		return
	end
	local cst = node.cst
	if not cst then
		cst = {}
		node.cst = cst
	end
	cst[field] = value
end

-- Appends a position to an array field such as commaPositions.
function Cst.pushPosition(p: Types.ParserState, node: Types.Node, field: string, tok: Types.Token?): ()
	if not p.storeCstData or not tok then
		return
	end
	local cst = node.cst
	if not cst then
		cst = {}
		node.cst = cst
	end
	local list = cst[field]
	if type(list) ~= "table" then
		list = {}
		cst[field] = list :: { Types.Position }
	end
	local positions = list :: { Types.Position }
	positions[#positions + 1] = { line = tok.line, column = tok.column }
end

-- Marks a punctuation token on a node with a generic name: open/close/op.
function Cst.mark(p: Types.ParserState, node: Types.Node, field: string, tok: Types.Token?): ()
	Cst.setPosition(p, node, field, tok)
end

return Cst
