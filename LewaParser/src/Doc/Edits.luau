-- Edit tables use 1-based byte indexes and an inclusive end index.
-- An insertion uses startIndex = endIndex + 1 (an empty range).
local Types = require(script.Parent.Parent.Types)

local Edits = {}

function Edits.replace(node: Types.Node, text: string): Types.Edit
	return {
		startIndex = node.startIndex,
		endIndex = node.endIndex,
		text = text,
	}
end

function Edits.remove(node: Types.Node): Types.Edit
	return {
		startIndex = node.startIndex,
		endIndex = node.endIndex,
		text = "",
	}
end

function Edits.insertBefore(node: Types.Node, text: string): Types.Edit
	return {
		startIndex = node.startIndex,
		endIndex = node.startIndex - 1,
		text = text,
	}
end

function Edits.insertAfter(node: Types.Node, text: string): Types.Edit
	return {
		startIndex = node.endIndex + 1,
		endIndex = node.endIndex,
		text = text,
	}
end

-- Formats one edit as a small before/after diff:
--   - old text
--   + new text
-- Long text is cut to maxLength (default 80) and ends with "...".
function Edits.format(edit: Types.Edit, source: string, maxLength: number?): string
	local limit = maxLength or 80
	local function cut(text: string): string
		if #text > limit then
			return string.sub(text, 1, limit) .. "..."
		end
		return text
	end
	local before = ""
	if type(edit.startIndex) == "number" and type(edit.endIndex) == "number" and edit.endIndex >= edit.startIndex then
		before = string.sub(source, edit.startIndex, edit.endIndex)
	end
	return "- " .. cut(before) .. "\n+ " .. cut(tostring(edit.text or ""))
end

-- Range edit for a name token given its first and last index.
function Edits.range(startIndex: number, endIndex: number, text: string): Types.Edit
	return {
		startIndex = startIndex,
		endIndex = endIndex,
		text = text,
	}
end

return Edits
