-- Long bracket helpers for [[...]], [=[...]=], and longer levels.
local LongBracket = {}

local byte = string.byte
local closers: { [number]: string } = { [0] = "]]" }

-- Checks whether a long bracket opens at `index`. Returns the level, or nil.
function LongBracket.openLevel(source: string, index: number, length: number): (number?, number?)
	if byte(source, index) ~= 91 then
		return nil
	end
	local i = index + 1
	while i <= length and byte(source, i) == 61 do
		i += 1
	end
	if i <= length and byte(source, i) == 91 then
		return i - index - 1, i + 1 -- level, content start
	end
	return nil
end

-- Finds the closing bracket for a level, starting at `from`.
-- Returns the start index of the closer, or nil.
function LongBracket.findClose(source: string, from: number, length: number, level: number): (number?, number?)
	local closer = closers[level]
	if not closer then
		closer = "]" .. string.rep("=", level) .. "]"
		closers[level] = closer
	end
	return string.find(source, closer, from, true)
end

return LongBracket
