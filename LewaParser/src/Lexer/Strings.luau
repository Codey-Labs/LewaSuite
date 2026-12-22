-- Scans quoted strings and long strings. Returns newIndex, decoded value, raw,
-- and an optional error message.
local Escapes = require(script.Parent.Escapes)
local LongBracket = require(script.Parent.LongBracket)

local Strings = {}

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

local function scanQuoted(
	source: string,
	bytes: { number },
	index: number,
	length: number,
	quote: number
): (number, string, string, string?)
	local chunkStart = index + 1
	local i = chunkStart
	local parts: { string }? = nil
	local count = 0
	local errorMessage: string? = nil
	while i <= length do
		local b = bytes[i]
		if b == quote then
			local value: string
			if parts then
				if i > chunkStart then
					count += 1
					parts[count] = sub(source, chunkStart, i - 1)
				end
				value = joinParts(parts, count)
			else
				value = sub(source, chunkStart, i - 1)
			end
			return i + 1, value, sub(source, index, i), errorMessage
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
		elseif b == 10 or b == 13 then
			-- Unescaped newline ends the string with an error.
			local value: string
			if parts then
				if i > chunkStart then
					count += 1
					parts[count] = sub(source, chunkStart, i - 1)
				end
				value = joinParts(parts, count)
			else
				value = sub(source, chunkStart, i - 1)
			end
			return i, value, sub(source, index, i - 1), errorMessage or "unterminated string"
		else
			i += 1
		end
	end
	local value: string
	if parts then
		if length >= chunkStart then
			count += 1
			parts[count] = sub(source, chunkStart, length)
		end
		value = joinParts(parts, count)
	else
		value = sub(source, chunkStart, length)
	end
	return length + 1, value, sub(source, index, length), errorMessage or "unterminated string"
end

local function scanLong(source: string, length: number, contentStart: number, level: number)
	local closeStart, closeEnd = LongBracket.findClose(source, contentStart, length, level)
	if not closeStart or not closeEnd then
		return length + 1, sub(source, contentStart), "unterminated string"
	end
	local content = sub(source, contentStart, closeStart - 1)
	-- A newline directly after the opening bracket is ignored.
	local first = byte(content, 1)
	if first == 10 then
		content = sub(content, 2)
	elseif first == 13 then
		if byte(content, 2) == 10 then
			content = sub(content, 3)
		else
			content = sub(content, 2)
		end
	end
	return closeEnd + 1, content, nil
end

function Strings.scan(
	source: string,
	index: number,
	length: number,
	bytes: { number }?
): (number, string, string, string?)
	local B = bytes or { byte(source, 1, length) }
	local first = B[index]
	if first == 91 then
		local level, contentStart = LongBracket.openLevel(source, index, length)
		if level and contentStart then
			local newIndex, value, err = scanLong(source, length, contentStart, level)
			return newIndex, value, sub(source, index, newIndex - 1), err
		end
	end
	return scanQuoted(source, B, index, length, first)
end

return Strings
