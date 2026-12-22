-- Applies non-overlapping edits to source text.
local Types = require(script.Parent.Parent.Types)

local ApplyEdits = {}

-- Returns newSource, or nil plus an error message for an invalid edit set.
function ApplyEdits.apply(source: string, edits: { Types.Edit }): (string?, string?)
	local length = #source
	local sorted: { Types.Edit } = {}
	for i = 1, #edits do
		sorted[i] = edits[i]
	end
	table.sort(sorted, function(a: Types.Edit, b: Types.Edit)
		if a.startIndex ~= b.startIndex then
			return a.startIndex < b.startIndex
		end
		return a.endIndex < b.endIndex
	end)

	-- Validate ranges and overlaps. Ranges are half-open [start, end + 1).
	local previousEnd = 0 -- exclusive end of the previous edit
	for i = 1, #sorted do
		local edit = sorted[i]
		local s = edit.startIndex
		local e = edit.endIndex
		if type(s) ~= "number" or type(e) ~= "number" then
			return nil, `edit {i} has a non-number range`
		end
		if s < 1 or e > length or e < s - 1 then
			return nil, `edit {i} has an invalid range`
		end
		if s < previousEnd then
			return nil, `edit {i} overlaps an earlier edit`
		end
		previousEnd = e + 1
	end

	local parts: { string } = {}
	local cursor = 1
	for i = 1, #sorted do
		local edit = sorted[i]
		if edit.startIndex > cursor then
			parts[#parts + 1] = string.sub(source, cursor, edit.startIndex - 1)
		end
		parts[#parts + 1] = edit.text
		cursor = edit.endIndex + 1
	end
	if cursor <= length then
		parts[#parts + 1] = string.sub(source, cursor)
	end
	return table.concat(parts), nil
end

return ApplyEdits
