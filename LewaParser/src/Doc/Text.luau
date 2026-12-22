-- Raw source text for a node.
local Types = require(script.Parent.Parent.Types)

local Text = {}

function Text.get(source: string, node: Types.Node?): string
	if not node then
		return source
	end
	local startIndex = node.startIndex
	local endIndex = node.endIndex
	if not startIndex or not endIndex or endIndex < startIndex then
		return ""
	end
	local length = #source
	if startIndex < 1 then
		startIndex = 1
	end
	if endIndex > length then
		endIndex = length
	end
	return string.sub(source, startIndex, endIndex)
end

return Text
