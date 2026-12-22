-- Decodes one backslash escape. `index` points to the character after "\".
-- Returns decoded text, the next index, and an optional error message.
local Escapes = {}

local byte = string.byte
local char = string.char
local sub = string.sub
local find = string.find

local simple: { [number]: string } = {
	[97] = "\a",
	[98] = "\b",
	[102] = "\f",
	[110] = "\n",
	[114] = "\r",
	[116] = "\t",
	[118] = "\v",
	[92] = "\\",
	[34] = '"',
	[39] = "'",
	[96] = "`",
	[123] = "{",
}

local function hexValue(b: number): number
	if b >= 48 and b <= 57 then
		return b - 48
	elseif b >= 65 and b <= 70 then
		return b - 55
	elseif b >= 97 and b <= 102 then
		return b - 87
	end
	return -1
end

function Escapes.decode(source: string, index: number, length: number): (string, number, string?)
	if index > length then
		return "", index, "unfinished escape sequence"
	end
	local b = byte(source, index)
	-- Line continuation: \ followed by a real newline.
	if b == 10 then
		return "\n", index + 1, nil
	end
	if b == 13 then
		if byte(source, index + 1) == 10 then
			return "\n", index + 2, nil
		end
		return "\n", index + 1, nil
	end
	local simpleValue = simple[b]
	if simpleValue then
		return simpleValue, index + 1, nil
	end
	if b == 122 then -- z
		-- Skip following whitespace, including newlines.
		local i = index + 1
		while i <= length do
			local c = byte(source, i)
			if c == 32 or c == 9 or c == 10 or c == 13 or c == 11 or c == 12 then
				i += 1
			else
				break
			end
		end
		return "", i, nil
	end
	if b == 120 then -- x
		local h1 = hexValue(byte(source, index + 1) or 0)
		local h2 = hexValue(byte(source, index + 2) or 0)
		if h1 >= 0 and h2 >= 0 then
			return char(h1 * 16 + h2), index + 3, nil
		end
		return "x", index + 1, "hexadecimal digit expected after \\x"
	end
	if b == 117 then -- u
		if byte(source, index + 1) ~= 123 then
			return "u", index + 1, "missing '{' after \\u"
		end
		local close = find(source, "}", index + 2, true)
		if not close then
			return "u", index + 1, "missing '}' in \\u escape"
		end
		local valid = close > index + 2
		if valid then
			for i = index + 2, close - 1 do
				if hexValue(byte(source, i)) < 0 then
					valid = false
					break
				end
			end
		end
		if not valid then
			return "u", close + 1, "invalid \\u escape"
		end
		local code = tonumber(sub(source, index + 2, close - 1), 16)
		if not code or code > 0x7FFFFFFF then
			return "u", close + 1, "invalid \\u escape value"
		end
		local ok, encoded = pcall(utf8.char, code)
		if not ok then
			return "u", close + 1, "invalid \\u escape value"
		end
		return encoded, close + 1, nil
	end
	if b >= 48 and b <= 57 then
		local value = b - 48
		local i = index + 1
		for _ = 1, 2 do
			local d = byte(source, i)
			if d and d >= 48 and d <= 57 then
				value = value * 10 + (d - 48)
				i += 1
			else
				break
			end
		end
		if value > 255 then
			return "", i, "decimal escape too large"
		end
		return char(value), i, nil
	end
	local ch = sub(source, index, index)
	return ch, index + 1, `invalid escape sequence '\\{ch}'`
end

return Escapes
