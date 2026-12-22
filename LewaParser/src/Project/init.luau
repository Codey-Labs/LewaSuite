-- Multi-file project layer. Each file keeps the full single-file Doc API and
-- gains resolved require edges plus graph queries.
local Types = require(script.Parent.Types)
local Enums = require(script.Parent.Enums)
local Doc = require(script.Parent.Doc)
local Files = require(script.Files)
local Graph = require(script.Graph)
local Cycles = require(script.Cycles)
local TopoOrder = require(script.TopoOrder)
local Impact = require(script.Impact)
local CommonDeps = require(script.CommonDeps)
local UnusedRequires = require(script.UnusedRequires)
local Stats = require(script.Stats)
local Duplicates = require(script.Duplicates)
local Audit = require(script.Parent.Analysis.Audit)

local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

-- Types ----------------------------------------------------------------------

export type ProjectFile = {
	id: string,
	source: string,
	doc: Doc.Doc,
	requires: { Types.RequireInfo },
	dependencies: { string },
	dependents: { string },
}

export type RequireEdge = {
	from: string,
	to: string?,
	raw: string,
	path: string?,
	kind: Types.Symbol,
	line: number,
	column: number,
	location: Types.Location?,
	confidence: Types.Symbol,
	node: Types.Node?,
	argument: Types.Node?,
}

type Pair = {
	id: string,
	source: string,
}

type FixRecord = {
	fileId: string,
	source: string?,
	error: string?,
}

type Public = {
	options: Types.Options,
	Enums: typeof(Enums),
	fileList: { ProjectFile },
	files: { [string]: ProjectFile },
	edges: { RequireEdge },
}

type Private = {
	pairs: { Pair },
	parsed: boolean,
	ruleIssues: { Types.Issue }?,
	typeInference: { [string]: Types.ModuleTypeInfo }?,
}

export type Project = typeof(setmetatable({} :: Public, PublicAPI))
type ProjectPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

local Private = setmetatable({} :: { [Project]: ProjectPrivate }, { __mode = "k" })

local Exposed = {}

-- Private methods -------------------------------------------------------------

function PrivateMethods:_parse(owner: Project): Project
	local fileList = Files.parseAll(self.pairs, owner.options)
	local filesById = {}
	for i = 1, #fileList do
		local file = fileList[i]
		filesById[file.id] = file
	end
	owner.fileList = fileList
	owner.files = filesById
	owner.edges = Graph.build(fileList, filesById, owner.options, Enums)
	self.parsed = true
	self.ruleIssues = nil
	self.typeInference = nil
	return owner
end

-- Public methods --------------------------------------------------------------

function PublicMethods:ParseAll(): Project
	Private[self]:_parse(self)
	return self
end

-- Re-parses one file and refreshes every require edge. Other file docs are
-- reused, not parsed again. Unknown ids are added at the end of the file list.
-- Returns the project (self).
function PublicMethods:UpdateFile(id: string | number, source: string): Project
	assert(type(source) == "string", "source must be a string")
	local idString = tostring(id)
	local private = Private[self]
	local entry: Pair? = nil
	local pairsList = private.pairs
	for i = 1, #pairsList do
		local item = pairsList[i]
		if item.id == idString then
			entry = item
			break
		end
	end
	if entry then
		entry.source = source
	else
		private.pairs[#private.pairs + 1] = { id = idString, source = source }
	end

	local record = self.files[idString]
	if record then
		record.source = source
		record.doc = Doc.new(source, self.options)
	else
		record = {
			id = idString,
			source = source,
			doc = Doc.new(source, self.options),
			requires = {},
			dependencies = {},
			dependents = {},
		}
	end

	local fileList = {}
	local filesById = {}
	local pairsList = private.pairs
	for i = 1, #pairsList do
		local item = pairsList[i]
		local file = if item.id == idString then record else self.files[item.id]
		if not file then
			file = {
				id = item.id,
				source = item.source,
				doc = Doc.new(item.source, self.options),
				requires = {},
				dependencies = {},
				dependents = {},
			}
		end
		file.requires = {}
		fileList[i] = file
		filesById[item.id] = file
	end
	self.fileList = fileList
	self.files = filesById
	self.edges = Graph.build(fileList, filesById, self.options, Enums)
	private.ruleIssues = nil
	private.typeInference = nil
	return self
end

-- File access ----------------------------------------------------------------

function PublicMethods:Files(): { ProjectFile }
	return self.fileList
end

function PublicMethods:File(id: string): ProjectFile?
	return self.files[id]
end

-- Graph queries --------------------------------------------------------------

function PublicMethods:Relations(): { RequireEdge }
	return self.edges
end

-- Direct requires of one file (unique target ids, in source order).
function PublicMethods:Dependencies(id: string): { string }
	local file = self.files[id]
	return if file then file.dependencies else {}
end

-- Files that directly require one file (unique ids, in project order).
function PublicMethods:Dependents(id: string): { string }
	local file = self.files[id]
	return if file then file.dependents else {}
end

function PublicMethods:Cycles(): { { string } }
	return Cycles.find(self.fileList, self.files)
end

function PublicMethods:Orphans(): { string }
	local result = {}
	local fileList = self.fileList
	for i = 1, #fileList do
		local file = fileList[i]
		if #file.dependents == 0 then
			result[#result + 1] = file.id
		end
	end
	return result
end

function PublicMethods:Unused(): { Types.Issue }
	return UnusedRequires.compute(self)
end

-- Shortest require chain from one file to another, both ends included.
-- Returns an array of file ids, or nil when no chain exists.
function PublicMethods:Path(from: string, to: string): { string }?
	if not self.files[from] or not self.files[to] then
		return nil
	end
	if from == to then
		return { from }
	end
	local previous: { [string]: string } = {}
	local seen: { [string]: boolean } = { [from] = true }
	local queue = { from }
	local head = 1
	while head <= #queue do
		local current = queue[head]
		head += 1
		local file = self.files[current]
		if file then
			local dependencies = file.dependencies
			for i = 1, #dependencies do
				local nextId = dependencies[i]
				if not seen[nextId] then
					seen[nextId] = true
					previous[nextId] = current
					if nextId == to then
						local chain = { to }
						local cursor: string? = current
						while cursor ~= nil do
							table.insert(chain, 1, cursor)
							cursor = previous[cursor]
						end
						return chain
					end
					queue[#queue + 1] = nextId
				end
			end
		end
	end
	return nil
end

-- Finds nodes of one kind (or an array of kinds) in every file, in file order.
-- Each result is { fileId, node }.
function PublicMethods:Find(kind: Types.Symbol | { Types.Symbol }): { { fileId: string, node: Types.Node } }
	local result = {}
	local fileList = self.fileList
	for i = 1, #fileList do
		local file = fileList[i]
		local nodes = file.doc:Find(kind)
		for j = 1, #nodes do
			result[#result + 1] = { fileId = file.id, node = nodes[j] }
		end
	end
	return result
end

-- Shared dependencies of two or more files. Accepts varargs or one array.
function PublicMethods:CommonDeps(...: string | { string }): { string }
	local first = ...
	local ids
	if type(first) == "table" then
		ids = first
	else
		ids = { ... }
	end
	return CommonDeps.compute(ids, self.files)
end

function PublicMethods:Impact(id: string): { string }
	return Impact.compute(id, self.files, self.fileList)
end

function PublicMethods:TopoOrder(): { string }
	return TopoOrder.compute(self.fileList, self.files)
end

-- Cross-file edits -----------------------------------------------------------

function PublicMethods:RenameGlobal(oldName: string, newName: string): { { fileId: string, edits: { Types.Edit } } }
	local result = {}
	local fileList = self.fileList
	for i = 1, #fileList do
		local file = fileList[i]
		local edits = file.doc:RenameGlobal(oldName, newName)
		if #edits > 0 then
			result[#result + 1] = { fileId = file.id, edits = edits }
		end
	end
	return result
end

-- Cross-file analysis --------------------------------------------------------

function PublicMethods:UnusedVariables(): { Types.Issue }
	local result = {}
	local fileList = self.fileList
	for i = 1, #fileList do
		local file = fileList[i]
		local issues = file.doc:UnusedVariables()
		for j = 1, #issues do
			local copy = table.clone(issues[j])
			copy.fileId = file.id
			result[#result + 1] = copy
		end
	end
	return result
end

function PublicMethods:Audit(): { Types.Issue }
	local result = {}
	local fileList = self.fileList
	for i = 1, #fileList do
		local file = fileList[i]
		local issues = file.doc:Audit()
		for j = 1, #issues do
			local copy = table.clone(issues[j])
			copy.fileId = file.id
			result[#result + 1] = copy
		end
	end
	return result
end

-- Runs active rules on every file. Issues keep file order and gain `fileId`.
-- With no options, the first result is cached (same as Doc:RunRules).
function PublicMethods:RunRules(options: Types.Options?): { Types.Issue }
	local private = Private[self]
	if options == nil then
		local cached = private.ruleIssues
		if not cached then
			cached = {}
			local fileList = self.fileList
			for i = 1, #fileList do
				local file = fileList[i]
				local issues = file.doc:RunRules()
				for j = 1, #issues do
					local copy = table.clone(issues[j])
					copy.fileId = file.id
					cached[#cached + 1] = copy
				end
			end
			private.ruleIssues = cached
		end
		return cached
	end
	local result = {}
	local fileList = self.fileList
	for i = 1, #fileList do
		local file = fileList[i]
		local issues = file.doc:RunRules(options)
		for j = 1, #issues do
			local copy = table.clone(issues[j])
			copy.fileId = file.id
			result[#result + 1] = copy
		end
	end
	return result
end

-- Fixes issues per file and returns changed sources in file order:
--   { fileId, source } for a changed file, or { fileId, error } when a fix fails.
-- Pass issues from project:RunRules to fix only those, or nil to fix all issues.
function PublicMethods:FixRules(issues: { Types.Issue }?, options: Types.Options?): { FixRecord }
	local list = issues or self:RunRules(options)
	local byFile = {}
	for i = 1, #list do
		local issue = list[i]
		local fileId = issue.fileId
		if fileId ~= nil then
			local group = byFile[fileId]
			if not group then
				group = {}
				byFile[fileId] = group
			end
			group[#group + 1] = issue
		end
	end
	local result = {}
	local fileList = self.fileList
	for i = 1, #fileList do
		local file = fileList[i]
		local group = byFile[file.id]
		if group then
			local source, err = file.doc:FixRules(group, options)
			if source ~= nil then
				if source ~= file.source then
					result[#result + 1] = { fileId = file.id, source = source }
				end
			else
				result[#result + 1] = { fileId = file.id, error = err }
			end
		end
	end
	return result
end

-- Infers module export types and module-aware annotations for every file.
-- Resolves require() edges, including export-based cyclic requires. Cached
-- until ParseAll or UpdateFile changes the project.
function PublicMethods:InferTypes(): { [string]: Types.ModuleTypeInfo }
	local private = Private[self]
	if private.typeInference ~= nil then
		return private.typeInference
	end
	local TypeInference = require(script.Parent.Analysis.TypeInference)
	local TypeAnnotations = require(script.Parent.Analysis.TypeAnnotations)
	local targetsByFile = {}
	local fileList = self.fileList
	for i = 1, #fileList do
		local file = fileList[i]
		local targets = {}
		local requires = file.requires
		for j = 1, #requires do
			local req = requires[j]
			if req.node ~= nil and req.target ~= nil then
				targets[req.node] = req.target
			end
		end
		targetsByFile[file.id] = targets
	end
	local orderedFiles = {}
	local order = TopoOrder.compute(fileList, self.files)
	for i = 1, #order do
		orderedFiles[i] = self.files[order[i]]
	end
	local raw = TypeInference.inferProject(orderedFiles, targetsByFile)
	local result: { [string]: Types.ModuleTypeInfo } = {}
	for i = 1, #fileList do
		local file = fileList[i]
		local info = raw[file.id]
		if info then
			result[file.id] = {
				fileId = file.id,
				exportType = info.exportType,
				exported = info.exported,
				annotations = TypeAnnotations.combine(file.doc, info.inferred),
			}
		end
	end
	private.typeInference = result
	return result
end

-- Returns the inferred export type for one file, or nil for an unknown id.
function PublicMethods:ModuleType(id: string): Types.InferredType?
	local types = self:InferTypes()
	local info = types[tostring(id)]
	if info == nil then
		return nil
	end
	return info.exportType
end

function PublicMethods:Stats(): Types.ProjectStats
	return Stats.compute(self.fileList)
end

function PublicMethods:Duplicates(): { Types.DuplicateGroup }
	return Duplicates.compute(self.fileList, self.options, Enums)
end

-- Constructor ----------------------------------------------------------------

-- files: array of { id, source } or map { [id] = source }
-- options: { paths = { [normalizedPath] = fileId }, ignorePattern, indent,
--            duplicatesMinLength }
function Exposed.new(files: { Types.FileInput } | { [string]: string }, options: Types.Options?): Project
	options = options or {}
	local pairsList = Files.normalize(files)
	local self = setmetatable({
		options = options,
		Enums = Enums,
		fileList = {},
		files = {},
		edges = {},
	} :: Public, PublicAPI)
	local private = setmetatable({
		pairs = pairsList,
		parsed = false,
		typeInference = nil,
	} :: Private, PrivateAPI)
	Private[self] = private
	private:_parse(self)
	return self
end

-- Convenience constructor that parses in one call.
function Exposed.parse(files: { Types.FileInput } | { [string]: string }, options: Types.Options?): Project
	return Exposed.new(files, options)
end

return Exposed
