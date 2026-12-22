-- Shared dependencies of several files.
local Types = require(script.Parent.Parent.Types)

local CommonDeps = {}

function CommonDeps.compute(ids: { string }, filesById: { [string]: Types.ProjectFileLike }): { string }
	if #ids == 0 then
		return {}
	end
	local first = filesById[ids[1]]
	if not first then
		return {}
	end
	local firstDeps = first.dependencies
	if #ids == 1 then
		local copy = {}
		for i = 1, #firstDeps do
			copy[i] = firstDeps[i]
		end
		return copy
	end
	local result = {}
	for j = 1, #firstDeps do
		local dep = firstDeps[j]
		local shared = true
		for i = 2, #ids do
			local file = filesById[ids[i]]
			if not file then
				shared = false
				break
			end
			local found = false
			local deps = file.dependencies
			for k = 1, #deps do
				if deps[k] == dep then
					found = true
					break
				end
			end
			if not found then
				shared = false
				break
			end
		end
		if shared then
			result[#result + 1] = dep
		end
	end
	return result
end

return CommonDeps
