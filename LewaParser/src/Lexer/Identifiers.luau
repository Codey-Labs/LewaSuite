local Identifiers = {}

local byte = string.byte
local find = string.find
local NAME_STOP = "[^0-9A-Za-z_]"

function Identifiers.isStart(ch: string): boolean
	if ch == "" then
		return false
	end
	local b = byte(ch)
	return (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95
end

function Identifiers.isContinue(ch: string): boolean
	if ch == "" then
		return false
	end
	local b = byte(ch)
	return (b >= 48 and b <= 57) or (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95
end

-- Byte-based helpers for hot loops.
function Identifiers.isStartByte(b: number): boolean
	return (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95
end

-- Returns the index after the identifier.
function Identifiers.scan(source: string, index: number, length: number): number
	local stop = find(source, NAME_STOP, index + 1)
	if stop then
		return stop
	end
	return length + 1
end

return Identifiers
