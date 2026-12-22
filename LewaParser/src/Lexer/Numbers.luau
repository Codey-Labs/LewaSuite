--!native
--!optimize 2
-- Scans Luau number literals: decimal, exponent, hex, binary, underscores,
-- and optional 64-bit integer literals such as 123i.
-- Also returns a parse result: Ok, Imprecise, HexOverflow, BinOverflow,
-- IntOverflow, or Malformed.
local Numbers = {}

local byte = string.byte
local sub = string.sub
local gsub = string.gsub
local format = string.format

local function isHexByte(b: number): boolean
	return (b >= 48 and b <= 57) or (b >= 65 and b <= 70) or (b >= 97 and b <= 102)
end

local function hexValue(b: number): number
	if b >= 48 and b <= 57 then
		return b - 48
	elseif b >= 65 and b <= 70 then
		return b - 55
	elseif b >= 97 and b <= 102 then
		return b - 87
	end
	return 0
end

local function isDigitByte(b: number): boolean
	return b >= 48 and b <= 57
end

local function isIdentifierByte(b: number): boolean
	return (b >= 48 and b <= 57)
		or (b >= 65 and b <= 90)
		or (b >= 97 and b <= 122)
		or b == 95
		or b >= 128
end

-- Parses an unsigned 64-bit integer into two 32-bit words.
-- Returns low, high, parseResult.
local function parseInteger64(digits: string, base: number): (number, number, string)
	if digits == "" then
		return 0, 0, "Malformed"
	end
	local low, high = 0, 0
	for i = 1, #digits do
		local b = byte(digits, i)
		local d: number
		if b >= 48 and b <= 57 then
			d = b - 48
		elseif b >= 65 and b <= 70 then
			d = b - 55
		elseif b >= 97 and b <= 102 then
			d = b - 87
		else
			return 0, 0, "Malformed"
		end
		if d >= base then
			return 0, 0, "Malformed"
		end
		local lowProduct = low * base + d
		local carry = math.floor(lowProduct / 4294967296)
		low = lowProduct - carry * 4294967296
		local highProduct = high * base + carry
		if highProduct > 4294967295 then
			return 0, 0, "IntOverflow"
		end
		high = highProduct
	end
	return low, high, "Ok"
end

local function strippedLength(clean: string, startIndex: number): number
	local i = startIndex
	local length = #clean
	while i <= length and byte(clean, i) == 48 do
		i += 1
	end
	return length - i + 1
end

-- Scans from `index` (the first digit, or "." followed by a digit).
-- Returns newIndex, value, raw, errorMessage, parseResult, isInteger, low, high.
function Numbers.scan(
	source: string,
	index: number,
	length: number,
	allowInteger: boolean?,
	bytes: { number }?
): (number, number | string, string, string?, string, boolean?, number?, number?)
	local B = bytes or { byte(source, 1, length) }
	local i = index
	local isHex = false
	local isBin = false
	if B[i] == 48 then
		local nb = B[i + 1]
		if nb == 120 or nb == 88 then
			isHex = true
			i += 2
		elseif nb == 98 or nb == 66 then
			isBin = true
			i += 2
		end
	end

	local hasUnderscore = false
	local hasDot = false
	local hasExp = false

	if isHex then
		while i <= length do
			local b = B[i]
			if (b >= 48 and b <= 57) or (b >= 65 and b <= 70) or (b >= 97 and b <= 102) then
				i += 1
			elseif b == 95 then
				hasUnderscore = true
				i += 1
			else
				break
			end
		end
		if B[i] == 46 then
			hasDot = true
			i += 1
			while i <= length do
				local b = B[i]
				if (b >= 48 and b <= 57) or (b >= 65 and b <= 70) or (b >= 97 and b <= 102) then
					i += 1
				elseif b == 95 then
					hasUnderscore = true
					i += 1
				else
					break
				end
			end
		end
		local e = B[i]
		if e == 112 or e == 80 then
			hasExp = true
			i += 1
			local sign = B[i]
			if sign == 43 or sign == 45 then
				i += 1
			end
			while i <= length do
				local b = B[i]
				if b >= 48 and b <= 57 then
					i += 1
				elseif b == 95 then
					hasUnderscore = true
					i += 1
				else
					break
				end
			end
		end
	elseif isBin then
		while i <= length do
			local b = B[i]
			if b == 48 or b == 49 then
				i += 1
			elseif b == 95 then
				hasUnderscore = true
				i += 1
			else
				break
			end
		end
	else
		while i <= length do
			local b = B[i]
			if b >= 48 and b <= 57 then
				i += 1
			elseif b == 95 then
				hasUnderscore = true
				i += 1
			else
				break
			end
		end
		if B[i] == 46 and B[i + 1] ~= 46 then
			hasDot = true
			i += 1
			while i <= length do
				local b = B[i]
				if b >= 48 and b <= 57 then
					i += 1
				elseif b == 95 then
					hasUnderscore = true
					i += 1
				else
					break
				end
			end
		end
		local e = B[i]
		if e == 101 or e == 69 then
			hasExp = true
			i += 1
			local sign = B[i]
			if sign == 43 or sign == 45 then
				i += 1
			end
			while i <= length do
				local b = B[i]
				if b >= 48 and b <= 57 then
					i += 1
				elseif b == 95 then
					hasUnderscore = true
					i += 1
				else
					break
				end
			end
		end
	end

	local numericEnd = i
	local isInteger = false
	if allowInteger and B[i] == 105 then -- 'i'
		local afterI = B[i + 1]
		if not afterI or not isIdentifierByte(afterI) then
			isInteger = true
			i += 1
		end
	end

	local errorMessage = nil
	-- A letter right after a number is malformed (for example 1abc).
	if not isInteger then
		local after = B[i]
		if after and isIdentifierByte(after) then
			local j = i + 1
			while j <= length do
				local c = B[j]
				if (c >= 48 and c <= 57)
					or (c >= 65 and c <= 90)
					or (c >= 97 and c <= 122)
					or c == 95
					or c >= 128
				then
					j += 1
				else
					break
				end
			end
			i = j
			errorMessage = "malformed number"
		end
	end
	local numericRaw = sub(source, index, numericEnd - 1)
	local raw = if i == numericEnd then numericRaw else sub(source, index, i - 1)
	local clean = if hasUnderscore then gsub(numericRaw, "_", "") else numericRaw

	if isInteger then
		local body = clean
		local base = 10
		if isHex then
			base = 16
			body = sub(clean, 3)
		elseif isBin then
			base = 2
			body = sub(clean, 3)
		end
		for k = 1, #body do
			local b = byte(body, k)
			if b == 46 or b == 112 or b == 80 or b == 101 or b == 69 then
				return i, raw, raw, "malformed integer", "Malformed", true, 0, 0
			end
		end
		local low, high, result = parseInteger64(body, base)
		if result == "Malformed" then
			return i, raw, raw, "malformed integer", result, true, 0, 0
		end
		if result ~= "Ok" then
			return i, raw, raw, "integer overflow", result, true, 0, 0
		end
		return i, raw, raw, nil, result, true, low, high
	end

	local value: number? = nil
	local parseResult = "Malformed"
	if isHex then
		local cleanLength = #clean
		local j = 3
		while j <= cleanLength do
			local b = byte(clean, j)
			if isHexByte(b) or b == 46 then
				j += 1
			else
				break
			end
		end
		local mantissaEnd = j - 1
		local validMantissa = mantissaEnd >= 3 and not (mantissaEnd == 3 and byte(clean, 3) == 46)
		if validMantissa then
			local result = 0
			local dotPos = 0
			local dots = 0
			for k = 3, mantissaEnd do
				if byte(clean, k) == 46 then
					dots += 1
					dotPos = k
				end
			end
			if dots <= 1 then
				local intEnd = if dotPos > 0 then dotPos - 1 else mantissaEnd
				for k = 3, intEnd do
					result = result * 16 + hexValue(byte(clean, k))
				end
				if dotPos > 0 and dotPos < mantissaEnd then
					local scale = 1 / 16
					for k = dotPos + 1, mantissaEnd do
						result += hexValue(byte(clean, k)) * scale
						scale /= 16
					end
				end
			end
			if j <= cleanLength then
				local b0 = byte(clean, j)
				local expValid = false
				if b0 == 112 or b0 == 80 then
					local k = j + 1
					local sign = byte(clean, k)
					if sign == 43 or sign == 45 then
						k += 1
					end
					local digitsStart = k
					while k <= cleanLength and isDigitByte(byte(clean, k)) do
						k += 1
					end
					expValid = k > digitsStart and k == cleanLength + 1
				end
				if expValid then
					local expText = tonumber(sub(clean, j + 1)) :: number
					result *= 2 ^ expText
					value = result
				else
					errorMessage = errorMessage or "malformed number"
				end
			else
				value = result
			end
		else
			errorMessage = errorMessage or "malformed number"
		end
		if value ~= nil then
			if hasDot or hasExp then
				parseResult = "Ok"
			elseif strippedLength(clean, 3) > 16 then
				parseResult = "HexOverflow"
			else
				parseResult = "Ok"
			end
		end
	elseif isBin then
		local digits = sub(clean, 3)
		if digits == "" then
			errorMessage = errorMessage or "malformed number"
		else
			value = tonumber(digits, 2)
			if value == nil then
				errorMessage = errorMessage or "malformed number"
			elseif strippedLength(clean, 3) > 64 then
				parseResult = "BinOverflow"
			else
				parseResult = "Ok"
			end
		end
	else
		value = tonumber(clean)
		if value == nil then
			errorMessage = errorMessage or "malformed number"
		elseif not hasDot and not hasExp then
			if value >= 9007199254740992 then
				local repr = format("%.0f", value)
				if repr ~= clean then
					parseResult = "Imprecise"
				else
					parseResult = "Ok"
				end
			else
				parseResult = "Ok"
			end
		else
			parseResult = "Ok"
		end
	end

	if parseResult == "Malformed" and errorMessage == nil then
		errorMessage = "malformed number"
	end
	return i, if value ~= nil then value else 0, raw, errorMessage, parseResult, false, nil, nil
end

return Numbers
