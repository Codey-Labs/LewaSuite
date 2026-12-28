--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Utils.MemoryUtils.SizeString
--
-- Converts byte counts to human-readable strings with appropriate
-- units (B, KB, MB, GB, TB, PB).
--
-- This is pure information — does NOT modify tensors or data.
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
local SizeString = {}

type Tensor = Types.Tensor

-- Cache for common sizes
local cache = {} :: {[string]: string}

local function formatBytes(bytes: number, decimals: number)
	if bytes < 0 then
		return "-" .. formatBytes(-bytes, decimals)
	end

	if bytes == 0 then
		return "0B"
	end

	decimals = decimals or 2

	-- Check cache for common sizes
	local cacheKey = bytes .. ":" .. decimals
	if cache[cacheKey] then
		return cache[cacheKey]
	end

	local units = { "B", "KB", "MB", "GB", "TB", "PB", "EB", "ZB", "YB" }
	local k = 1024

	local unitIndex = math.floor(math.log(bytes) / math.log(k))
	local value = bytes / (k ^ unitIndex)

	local result

	if unitIndex == 0 then
		-- Bytes: no decimals
		result = string.format("%dB", math.floor(value))
	else
		-- Format with decimals
		local format = "%." .. tostring(decimals) .. "f%s"
		result = string.format(format, value, units[unitIndex + 1])
	end

	cache[cacheKey] = result
	return result
end

--// Public API //--

--- Convert bytes to human-readable string.
--- @param bytes number — The number of bytes
--- @param decimals? number — Decimal places (default: 2)
--- @return string
function SizeString.Format(bytes: number, decimals: number)
	return formatBytes(bytes, decimals)
end

--- Format tensor size.
--- @param tensor Types.Tensor — The tensor
--- @param decimals? number — Decimal places (default: 2)
--- @return string
function SizeString.Tensor(tensor: Tensor, decimals)
	local bytes = tensor:nbytes()
	return formatBytes(bytes, decimals)
end

--- Format shape + size together.
--- @param tensor Types.Tensor — The tensor
--- @param decimals? number — Decimal places (default: 2)
--- @return string
function SizeString.ShapeAndSize(tensor: Tensor, decimals: number)
	local shapeStr = table.concat(tensor.shape, "×")
	local sizeStr = SizeString.Tensor(tensor, decimals)
	return string.format("%s (%s)", shapeStr, sizeStr)
end

--- Format only the size part of a shape's total elements.
--- @param numel number — Number of elements
--- @param byteSize number — Bytes per element
--- @param decimals? number — Decimal places (default: 2)
--- @return string
function SizeString.ByElements(numel: number, byteSize: number, decimals: number)
	return formatBytes(numel * byteSize, decimals)
end

return SizeString