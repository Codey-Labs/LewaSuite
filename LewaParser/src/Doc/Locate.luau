-- Finds the deepest node that contains a 0-based line and column.
local Types = require(script.Parent.Parent.Types)
local Walk = require(script.Parent.Walk)

local Locate = {}

local function beforeOrEqual(line1: number, col1: number, line2: number, col2: number): boolean
	return line1 < line2 or (line1 == line2 and col1 <= col2)
end

function Locate.at(root: Types.Node, line: number, column: number): Types.Node?
	local best: Types.Node? = nil
	local bestDepth = -1
	Walk.walk(root, function(node: Types.Node, _parent: Types.Node?, depth: number)
		local loc = node.location
		if not loc then
			return
		end
		local beginLine, beginCol = loc.begin.line, loc.begin.column
		local endLine, endCol = loc.end_.line, loc.end_.column
		-- Zero-width nodes (empty blocks) do not contain positions.
		if beginLine == endLine and beginCol == endCol then
			return
		end
		local afterBegin = not beforeOrEqual(line, column, beginLine, beginCol) -- pos > begin
		local beforeEnd = beforeOrEqual(line, column, endLine, endCol) -- pos <= end
		-- Begin is inclusive, end is exclusive.
		if (line > beginLine or (line == beginLine and column >= beginCol)) and (line < endLine or (line == endLine and column < endCol)) then
			if depth > bestDepth then
				best = node
				bestDepth = depth
			end
		end
	end)
	return best
end

return Locate
