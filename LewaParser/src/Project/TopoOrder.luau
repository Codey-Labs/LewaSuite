-- Computes a load order with dependencies before dependents. Cycle edges are
-- skipped where needed so the result always contains every file once.
local Types = require(script.Parent.Parent.Types)

local TopoOrder = {}

function TopoOrder.compute(fileList: { Types.ProjectFileLike }, filesById: { [string]: Types.ProjectFileLike }): { string }
	local state = {} -- 1 = visiting, 2 = done
	local order = {}

	local function visit(id)
		if state[id] == 2 or state[id] == 1 then
			return
		end
		state[id] = 1
		local file = filesById[id]
		if file then
			local dependencies = file.dependencies
			for i = 1, #dependencies do
				visit(dependencies[i])
			end
		end
		state[id] = 2
		order[#order + 1] = id
	end

	for i = 1, #fileList do
		visit(fileList[i].id)
	end
	return order
end

return TopoOrder
