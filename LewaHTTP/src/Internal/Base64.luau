--!strict
--!optimize 2
-- Base64 encoding for Basic auth. Input bytes above 127 are encoded as raw bytes.

local alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
local chars: { string } = table.create(64)
for i = 1, 64 do
	chars[i] = string.sub(alphabet, i, i)
end
table.freeze(chars)

local function Encode(text: string): string
	local length = #text
	if length == 0 then
		return ""
	end
	local out = table.create(math.ceil(length / 3) * 4)
	local outIndex = 0
	local i = 1
	while i <= length do
		local b1 = string.byte(text, i) :: number
		local b2 = string.byte(text, i + 1)
		local b3 = string.byte(text, i + 2)
		local combined = b1 * 65536 + (if b2 ~= nil then b2 * 256 else 0) + (if b3 ~= nil then b3 else 0)
		outIndex += 1
		out[outIndex] = chars[math.floor(combined / 262144) % 64 + 1]
		outIndex += 1
		out[outIndex] = chars[math.floor(combined / 4096) % 64 + 1]
		if b2 ~= nil then
			outIndex += 1
			out[outIndex] = chars[math.floor(combined / 64) % 64 + 1]
		else
			outIndex += 1
			out[outIndex] = "="
		end
		if b3 ~= nil then
			outIndex += 1
			out[outIndex] = chars[combined % 64 + 1]
		else
			outIndex += 1
			out[outIndex] = "="
		end
		i += 3
	end
	return table.concat(out)
end

return table.freeze({
	Encode = Encode,
})
