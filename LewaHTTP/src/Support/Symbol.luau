--!strict
--!optimize 2
-- Creates one opaque identity symbol per enum member.
local Types = require(script.Parent.Parent.Types)

local function createSymbol<Group>(group: Group, name: string): Types.EnumSymbol<Group>
	local value = newproxy(true)
	local metatable = getmetatable(value) :: { __tostring: () -> string }
	metatable.__tostring = function(): string
		return "LewaHTTP." .. group .. "." .. name
	end
	return value :: Types.EnumSymbol<Group>
end

return table.freeze({
	createSymbol = createSymbol,
})
