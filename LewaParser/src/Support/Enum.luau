-- Builds one frozen enum table from a list of names.
local createSymbol = require(script.Parent.Symbol)
local Types = require(script.Parent.Parent.Types)

local function createEnum(namespace: string, names: { string }): { [string]: Types.Symbol }
	local result: { [string]: Types.Symbol } = {}
	for _, name in ipairs(names) do
		result[name] = createSymbol(namespace .. "." .. name)
	end
	return table.freeze(result)
end

return createEnum
