-- Extracts Luau hot comments such as --!strict and --!optimize 2.
local Types = require(script.Parent.Parent.Types)

local HotComments = {}

function HotComments.extract(comments: { Types.Comment }, tokens: { Types.Token }?): { Types.HotComment }
	if #comments == 0 then
		return {}
	end
	local result = {}
	local firstTokenStart = math.huge
	if tokens and tokens[1] then
		firstTokenStart = tokens[1].startIndex
	end
	for i = 1, #comments do
		local comment = comments[i]
		if not comment.isLong and string.sub(comment.text, 1, 1) == "!" then
			local body = string.sub(comment.text, 2)
			local name, rest = string.match(body, "^(%w+)%s*(.*)$")
			if name then
				rest = string.match(rest, "^%s*(.-)%s*$")
				result[#result + 1] = {
					name = name,
					value = if rest ~= "" then rest else nil,
					location = comment.location,
					comment = comment,
					header = comment.startIndex < firstTokenStart,
				}
			end
		end
	end
	return result
end

return HotComments
