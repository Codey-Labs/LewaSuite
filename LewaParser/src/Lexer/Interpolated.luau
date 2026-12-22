-- Scans one chunk of an interpolated string, starting just after ` or }.
-- Returns newIndex, decoded chunk, raw chunk, terminator ("`" or "{"), error.
local Escapes = require(script.Parent.Escapes)

local Interpolated = {}

local byte = string.byte
local sub = string.sub

local function joinParts(parts: { string }, count: number): string
	if count == 0 then
		return ""
	elseif count == 1 then
		return parts[1]
	end
	return table.concat(parts)
end

function Interpolated.scanChunk(
	source: string,
	index: number,
	length: number,
	bytes: { number }?
): (number, string, string, string, string?)
	local B = bytes or { byte(source, 1, length) }
	local rawStart = index
	local chunkStart = index
	local i = index
	local parts: { string }? = nil
	local count = 0
	local errorMessage: string? = nil
	while i <= length do
		local b = B[i]
		if b == 96 or b == 123 then -- ` or {
			local chunk: string
			if parts then
				if i > chunkStart then
					count += 1
					parts[count] = sub(source, chunkStart, i - 1)
				end
				chunk = joinParts(parts, count)
			else
				chunk = sub(source, chunkStart, i - 1)
			end
			return i + 1, chunk, sub(source, rawStart, i - 1), if b == 96 then "`" else "{", errorMessage
		elseif b == 92 then -- backslash
			if not parts then
				parts = {}
				if i > chunkStart then
					count += 1
					parts[count] = sub(source, chunkStart, i - 1)
				end
			elseif i > chunkStart then
				count += 1
				parts[count] = sub(source, chunkStart, i - 1)
			end
			local decoded, nextIndex, err = Escapes.decode(source, i + 1, length)
			if decoded ~= "" then
				count += 1
				parts[count] = decoded
			end
			if err and not errorMessage then
				errorMessage = err
			end
			i = nextIndex
			chunkStart = i
		else
			i += 1
		end
	end
	local chunk: string
	if parts then
		if length >= chunkStart then
			count += 1
			parts[count] = sub(source, chunkStart, length)
		end
		chunk = joinParts(parts, count)
	else
		chunk = sub(source, chunkStart, length)
	end
	return length + 1, chunk, sub(source, rawStart), "", errorMessage or "unterminated string"
end

return Interpolated
