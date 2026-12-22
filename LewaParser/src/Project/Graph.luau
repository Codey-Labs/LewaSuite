-- Builds require edges between project files.
local Types = require(script.Parent.Parent.Types)
local Resolver = require(script.Parent.Resolver)

local Graph = {}

-- Returns edges (all requires, resolved or not) and fills file.requires,
-- file.dependencies, and file.dependents.
function Graph.build(fileList: { Types.ProjectFileLike }, filesById: { [string]: Types.ProjectFileLike }, options: Types.Options?, E: { [string]: { [string]: Types.Symbol } }): { Types.RequireEdge }
	local paths = options and options.paths
	local edges = {}
	for i = 1, #fileList do
		local file = fileList[i]
		local requires = file.doc:Requires()
		local depSeen = {}
		file.dependencies = {}
		for j = 1, #requires do
			local req = requires[j]
			local target, confidence = Resolver.resolve(req.path, req.kind, filesById, fileList, paths, E)
			local edge = {
				from = file.id,
				to = target,
				raw = req.raw,
				path = req.path,
				kind = req.kind,
				line = req.line,
				column = req.column,
				location = req.location,
				confidence = confidence,
				node = req.node,
				argument = req.argument,
			}
			req.target = target
			req.confidence = confidence
			file.requires[#file.requires + 1] = req
			edges[#edges + 1] = edge
			if target and not depSeen[target] then
				depSeen[target] = true
				file.dependencies[#file.dependencies + 1] = target
			end
		end
	end

	-- Dependents lists.
	for i = 1, #fileList do
		fileList[i].dependents = {}
	end
	for i = 1, #fileList do
		local file = fileList[i]
		local dependencies = file.dependencies
		for j = 1, #dependencies do
			local target = filesById[dependencies[j]]
			if target then
				target.dependents[#target.dependents + 1] = file.id
			end
		end
	end
	return edges
end

return Graph
