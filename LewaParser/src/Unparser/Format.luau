-- Text shaping helpers for the unparser: string escaping, joins, indentation.
local Types = require(script.Parent.Parent.Types)

local Format = {}

local simpleEscapes: { [string]: string } = {
	["\\"] = "\\\\",
	['"'] = '\\"',
	["\n"] = "\\n",
	["\r"] = "\\r",
	["\t"] = "\\t",
	["\0"] = "\\0",
}

function Format.quote(value: string): string
	local parts: { string } = { '"' }
	for i = 1, #value do
		local c = string.sub(value, i, i)
		local escape: string? = simpleEscapes[c]
		if escape then
			parts[#parts + 1] = escape
		elseif string.byte(c) < 32 or string.byte(c) == 127 then
			parts[#parts + 1] = string.format("\\%03d", string.byte(c))
		else
			parts[#parts + 1] = c
		end
	end
	parts[#parts + 1] = '"'
	return table.concat(parts)
end

function Format.interpText(value: string): string
	local parts: { string } = {}
	for i = 1, #value do
		local c = string.sub(value, i, i)
		if c == "\\" then
			parts[#parts + 1] = "\\\\"
		elseif c == "`" then
			parts[#parts + 1] = "\\`"
		elseif c == "{" then
			parts[#parts + 1] = "\\{"
		elseif c == "\n" then
			parts[#parts + 1] = "\\n"
		elseif c == "\r" then
			parts[#parts + 1] = "\\r"
		else
			parts[#parts + 1] = c
		end
	end
	return table.concat(parts)
end

function Format.join(parts: { string }, separator: string): string
	return table.concat(parts, separator)
end

function Format.pad(u: Types.UnparserState, level: number): string
	if level <= 0 then
		return ""
	end
	return string.rep(u.indent, level)
end

-- Wraps an expression in brackets, adding spaces when the text begins with
-- '[' or ends with ']' so that long brackets cannot merge with the delimiters.
function Format.bracket(text: string): string
	local startsBracket = string.sub(text, 1, 1) == "["
	local endsBracket = string.sub(text, -1) == "]"
	if startsBracket or endsBracket then
		return "[ " .. text .. " ]"
	end
	return "[" .. text .. "]"
end

return Format
