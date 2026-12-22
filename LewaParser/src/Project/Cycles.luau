-- Finds groups of files that require each other (strongly connected components).
local Types = require(script.Parent.Parent.Types)

local Cycles = {}

function Cycles.find(fileList: { Types.ProjectFileLike }, filesById: { [string]: Types.ProjectFileLike }): { { string } }
	local fileOrder = {}
	for i = 1, #fileList do
		fileOrder[fileList[i].id] = i
	end
	local index = 0
	local indices = {}
	local lowlink = {}
	local onStack = {}
	local stack = {}
	local result = {}

	local function strongConnect(id)
		index += 1
		indices[id] = index
		lowlink[id] = index
		stack[#stack + 1] = id
		onStack[id] = true

		local file = filesById[id]
		if file then
			local dependencies = file.dependencies
			for i = 1, #dependencies do
				local target = dependencies[i]
				if not indices[target] then
					strongConnect(target)
					if lowlink[target] < lowlink[id] then
						lowlink[id] = lowlink[target]
					end
				elseif onStack[target] then
					if indices[target] < lowlink[id] then
						lowlink[id] = indices[target]
					end
				end
			end
		end

		if lowlink[id] == indices[id] then
			local component = {}
			while true do
				local member = table.remove(stack)
				onStack[member] = nil
				component[#component + 1] = member
				if member == id then
					break
				end
			end
			local isCycle = #component > 1
			if not isCycle and #component == 1 then
				local selfFile = filesById[component[1]]
				if selfFile then
					local dependencies = selfFile.dependencies
					for i = 1, #dependencies do
						if dependencies[i] == component[1] then
							isCycle = true
							break
						end
					end
				end
			end
			if isCycle then
				-- Sort members into project file order for stable output.
				table.sort(component, function(a, b)
					return (fileOrder[a] or 0) < (fileOrder[b] or 0)
				end)
				result[#result + 1] = component
			end
		end
	end

	for i = 1, #fileList do
		local id = fileList[i].id
		if not indices[id] then
			strongConnect(id)
		end
	end
	return result
end

return Cycles
