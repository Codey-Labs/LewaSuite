-- Collects every node whose kind matches one or more given kinds.
local Types = require(script.Parent.Parent.Types)
local Walk = require(script.Parent.Walk)

local Find = {}

function Find.collect(root: Types.Node, kindOrKinds: Types.Symbol | { Types.Symbol }): { Types.Node }
	local wanted = kindOrKinds
	if type(wanted) == "table" then
		-- Array of kinds: convert to a set once.
		local set = {}
		for i = 1, #wanted do
			set[wanted[i]] = true
		end
		local results = {}
		Walk.walk(root, function(node)
			if set[node.kind] ~= nil then
				results[#results + 1] = node
			end
		end)
		return results
	end
	local results = {}
	Walk.walk(root, function(node)
		if node.kind == wanted then
			results[#results + 1] = node
		end
	end)
	return results
end

-- Accepts a symbol, or an array of symbols. Arrays are converted to a set once.
Find.toSet = function(kindOrKinds: Types.Symbol | { Types.Symbol }): { [Types.Symbol]: boolean }?
	if type(kindOrKinds) == "table" then
		local set = {}
		for i = 1, #kindOrKinds do
			set[kindOrKinds[i]] = true
		end
		return set
	end
	return nil
end

return Find
