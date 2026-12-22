-- Creates an opaque symbol value. Symbols compare by identity and print with a
-- readable label. Used for node kinds, operators, and other fixed values.
local Types = require(script.Parent.Parent.Types)

local function createSymbol(name: string?): Types.Symbol
	local symbol: Types.Symbol = newproxy(true)
	local label = if name then `Symbol("{name}")` else "Symbol()"
	getmetatable(symbol).__tostring = function()
		return label
	end
	return symbol :: Types.Symbol
end

return createSymbol
