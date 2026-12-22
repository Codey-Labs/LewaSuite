-- Per-file and total statistics for a project.
local Types = require(script.Parent.Parent.Types)

local Stats = {}

function Stats.compute(fileList: { Types.ProjectFileLike }): Types.ProjectStats
	local perFile = {}
	local total = {
		files = #fileList,
		lines = 0,
		bytes = 0,
		statements = 0,
		functions = 0,
		loops = 0,
		branches = 0,
		maxNesting = 0,
	}
	for i = 1, #fileList do
		local file = fileList[i]
		local c = file.doc:Complexity()
		perFile[i] = {
			id = file.id,
			lines = c.lines,
			bytes = c.bytes,
			statements = c.statements,
			functions = c.functions,
			loops = c.loops,
			branches = c.branches,
			maxNesting = c.maxNesting,
			score = c.score,
		}
		total.lines += c.lines
		total.bytes += c.bytes
		total.statements += c.statements
		total.functions += c.functions
		total.loops += c.loops
		total.branches += c.branches
		if c.maxNesting > total.maxNesting then
			total.maxNesting = c.maxNesting
		end
	end
	return { files = perFile, total = total }
end

return Stats
