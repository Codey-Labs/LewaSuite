-- Files affected when one file changes: all transitive dependents.
local Types = require(script.Parent.Parent.Types)

local Impact = {}

function Impact.compute(id: string, filesById: { [string]: Types.ProjectFileLike }, fileList: { Types.ProjectFileLike }): { string }
	local seen = {}
	local queue = { id }
	local head = 1
	local result = {}
	while head <= #queue do
		local current = queue[head]
		head += 1
		local file = filesById[current]
		if file then
			local dependents = file.dependents
			for i = 1, #dependents do
				local dependent = dependents[i]
				if not seen[dependent] and dependent ~= id then
					seen[dependent] = true
					result[#result + 1] = dependent
					queue[#queue + 1] = dependent
				end
			end
		end
	end
	-- Order by project declaration order for stable output.
	local position = {}
	for i = 1, #fileList do
		position[fileList[i].id] = i
	end
	table.sort(result, function(a, b)
		return (position[a] or 1e9) < (position[b] or 1e9)
	end)
	return result
end

return Impact
