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

--[=[
	A multi-file project layer. Each file keeps the full single-file [Doc]
	API and gains resolved require edges and graph queries. Create a project
	with `LewaParser.Project.new(files, options?)`.

	```lua
	local project = LewaParser.Project.new({
		Main = [[
			local Util = require(script.Parent.Util)
			print(Util.run())
		]],
		Util = "return { run = function() return 42 end }",
	})

	print(#project:Files()) -- 2
	print(table.concat(project:Dependencies("Main"), ", ")) -- Util
	```

	@class Project
	@__index PublicMethods
]=]

--[=[
	Parse options used for this project, including `paths` and
	`duplicatesMinLength`.
	@prop options Types.Options
	@within Project
	@readonly
]=]

--[=[
	All project files in order. Each entry has `id`, `source`, `doc`,
	`requires`, `dependencies` and `dependents`.
	@prop fileList { ProjectFile }
	@within Project
	@readonly
]=]

--[=[
	Project files by id.
	@prop files { [string]: ProjectFile }
	@within Project
	@readonly
]=]

--[=[
	The enum table used by this project.
	@prop Enums Types.EnumsTable
	@within Project
	@readonly
]=]

--[=[
	All require edges, in file order.
	@prop edges { RequireEdge }
	@within Project
	@readonly
]=]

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

--[=[
	Parses every file again and rebuilds require edges. Cached rule issues and
	type inference are cleared.

	```lua
	local project = LewaParser.Project.new({ Main = "return 1" })
	local oldDoc = project:File("Main").doc

	project:ParseAll()
	print(project:File("Main").doc ~= oldDoc) -- true
	```

	@return Project -- The same project.
	@within Project
]=]
function PublicMethods:ParseAll(): Project
	Private[self]:_parse(self)
	return self
end

-- Re-parses one file and refreshes every require edge. Other file docs are
-- reused, not parsed again. Unknown ids are added at the end of the file list.
-- Returns the project (self).
--[=[
	Reparses one file and refreshes every require edge. The Doc objects of
	other files are reused. An unknown id is added at the end of the file list.
	Cached rule issues and type inference are cleared.

	```lua
	local project = LewaParser.Project.new({
		Main = "return 1",
		Util = "return {}",
	})

	project:UpdateFile("Util", "return { value = 1 }")
	print(project:File("Util").source) -- return { value = 1 }

	project:UpdateFile("Extra", "return 2")
	print(#project:Files()) -- 3
	```

	@param id string | number -- File id to update, or a new id to add. Numbers are converted to strings.
	@param source string -- New source text for the file.
	@return Project -- The same project.
	@within Project
]=]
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

--[=[
	Returns all project files in project order.

	```lua
	local project = LewaParser.Project.new({
		Main = "return 1",
		Util = "return 2",
	})

	print(#project:Files(), project:Files()[1].id) -- 2 Main
	```

	@return { ProjectFile } -- The project files.
	@within Project
]=]
function PublicMethods:Files(): { ProjectFile }
	return self.fileList
end

--[=[
	Returns one project file, or `nil` for an unknown id.

	```lua
	local project = LewaParser.Project.new({ Main = "return 1" })
	print(project:File("Main").id) -- Main
	print(project:File("Unknown")) -- nil
	```

	@param id string -- File id.
	@return ProjectFile? -- The file record, or `nil` when the id is not found.
	@within Project
]=]
function PublicMethods:File(id: string): ProjectFile?
	return self.files[id]
end

-- Graph queries --------------------------------------------------------------

--[=[
	Returns all require edges, in file order. Each edge has `from`, `to`,
	`raw`, `path`, `kind`, `line`, `column`, `location`, `confidence`, `node`
	and `argument`.

	```lua
	local project = LewaParser.Project.new({
		Main = "local Util = require(script.Parent.Util)",
		Util = "return {}",
	})

	local edge = project:Relations()[1]
	print(edge.from, edge.to) -- Main Util
	```

	@return { RequireEdge } -- All require edges.
	@within Project
]=]
function PublicMethods:Relations(): { RequireEdge }
	return self.edges
end

-- Direct requires of one file (unique target ids, in source order).
--[=[
	Returns the unique ids that one file directly requires, in source order.
	Returns an empty table for an unknown id.

	```lua
	local project = LewaParser.Project.new({
		Main = [[
			local Util = require(script.Parent.Util)
			local Config = require(script.Parent.Config)
			print(Util.run(Config.value))
		]],
		Util = [[
			local Config = require(script.Parent.Config)
			return { run = function(v) return v + Config.value end }
		]],
		Config = "return { value = 1 }",
	})

	print(table.concat(project:Dependencies("Main"), ", ")) -- Util, Config
	```

	@param id string -- File id.
	@return { string } -- Direct dependency ids.
	@within Project
]=]
function PublicMethods:Dependencies(id: string): { string }
	local file = self.files[id]
	return if file then file.dependencies else {}
end

-- Files that directly require one file (unique ids, in project order).
--[=[
	Returns the unique ids that directly require one file, in project order.
	Returns an empty table for an unknown id.

	```lua
	local project = LewaParser.Project.new({
		Main = "local Util = require(script.Util)",
		Util = "return {}",
	})

	print(table.concat(project:Dependents("Util"), ", ")) -- Main
	```

	@param id string -- File id.
	@return { string } -- Ids of files that directly require this file.
	@within Project
]=]
function PublicMethods:Dependents(id: string): { string }
	local file = self.files[id]
	return if file then file.dependents else {}
end

--[=[
	Returns each require cycle as a list of file ids.

	```lua
	local project = LewaParser.Project.new({
		A = [[
			local B = require(script.B)
			return B
		]],
		B = [[
			local A = require(script.A)
			return A
		]],
	})

	local cycles = project:Cycles()
	print(#cycles) -- 1
	print(table.concat(cycles[1], ", ")) -- A, B
	```

	@return { { string } } -- One array of file ids per cycle.
	@within Project
]=]
function PublicMethods:Cycles(): { { string } }
	return Cycles.find(self.fileList, self.files)
end

--[=[
	Returns files with no dependents.

	```lua
	local project = LewaParser.Project.new({
		Main = "local Util = require(script.Util)",
		Util = "return {}",
	})

	print(table.concat(project:Orphans(), ", ")) -- Main
	```

	@return { string } -- File ids with no dependents.
	@within Project
]=]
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

--[=[
	Returns issues for resolved requires that are never used. The issue has
	`fileId`, `target`, `kind` (`UnusedRequiredModule`), `reason` (`NeverRead`),
	`severity` (`Warning`), `name`, `variable`, `raw`, `path`, `node`,
	`location` and `message`.

	```lua
	local project = LewaParser.Project.new({
		A = [[
			local unused = 1
			print(1)
			local B = require(script.B)
		]],
		B = "return { x = 1 }",
	})

	for _, issue in ipairs(project:Unused()) do
		print(issue.fileId, issue.message) -- A module 'script.B' is required but never used
	end
	```

	@return { Types.Issue } -- Issues for unused resolved requires.
	@within Project
]=]
function PublicMethods:Unused(): { Types.Issue }
	return UnusedRequires.compute(self)
end

-- Shortest require chain from one file to another, both ends included.
-- Returns an array of file ids, or nil when no chain exists.
--[=[
	Returns the shortest require chain from one file to another, both ends
	included. Returns `nil` when either id is unknown or no chain exists.
	Returns `{ from }` when `from` equals `to`.

	```lua
	local project = LewaParser.Project.new({
		Main = "local Util = require(script.Util)",
		Util = "return {}",
	})

	print(table.concat(project:Path("Main", "Util") or {}, " -> ")) -- Main -> Util
	print(project:Path("Util", "Main")) -- nil
	```

	@param from string -- Start file id.
	@param to string -- Target file id.
	@return { string }? -- File ids from start to target, or `nil`.
	@within Project
]=]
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
--[=[
	Finds nodes of one kind or many kinds in every file, in file order.

	```lua
	local E = LewaParser.Enums
	local project = LewaParser.Project.new({
		A = "return 1",
		B = "return 2",
	})

	for _, hit in ipairs(project:Find(E.Statements.Return)) do
		print(hit.fileId) -- A, then B
	end
	```

	@param kind Types.Symbol | { Types.Symbol } -- Kind symbol, or an array of kind symbols.
	@return { { fileId: string, node: Types.Node } } -- Matching nodes with the id of the file that holds them.
	@within Project
]=]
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
--[=[
	Returns dependencies shared by two or more files. Accepts file ids as
	varargs, or one array of ids.

	```lua
	local project = LewaParser.Project.new({
		Main = [[
			local Util = require(script.Parent.Util)
			local Config = require(script.Parent.Config)
			print(Util.run(Config.value))
		]],
		Util = [[
			local Config = require(script.Parent.Config)
			return { run = function(v) return v + Config.value end }
		]],
		Config = "return { value = 1 }",
	})

	print(table.concat(project:CommonDeps("Main", "Util"), ", ")) -- Config
	```

	@param ... string | { string } -- Two or more file ids, or one array of file ids.
	@return { string } -- Ids required by every given file.
	@within Project
]=]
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

--[=[
	Returns files that depend on one file, directly or through other files, in
	project order.

	```lua
	local project = LewaParser.Project.new({
		Main = "local Util = require(script.Util)",
		Util = "return {}",
	})

	print(table.concat(project:Impact("Util"), ", ")) -- Main
	```

	@param id string -- File id.
	@return { string } -- Ids of files affected by a change to this file.
	@within Project
]=]
function PublicMethods:Impact(id: string): { string }
	return Impact.compute(id, self.files, self.fileList)
end

--[=[
	Returns file ids in dependency order, with dependencies first. Back edges
	in a cycle are skipped so every file appears once.

	```lua
	local project = LewaParser.Project.new({
		Main = "local Util = require(script.Util)",
		Util = "return {}",
	})

	print(table.concat(project:TopoOrder(), ", ")) -- Util, Main
	```

	@return { string } -- File ids in dependency order.
	@within Project
]=]
function PublicMethods:TopoOrder(): { string }
	return TopoOrder.compute(self.fileList, self.files)
end

-- Cross-file edits -----------------------------------------------------------

--[=[
	Returns edits to rename a global across all files, grouped by file id.
	Apply each edit list with `file.doc:Apply` and call `UpdateFile` when you
	want to keep the new source.

	```lua
	local project = LewaParser.Project.new({
		A = "print(1)",
		B = "print(2)",
		C = "return 3",
	})

	local records = project:RenameGlobal("print", "log")
	print(#records) -- 2

	for _, record in ipairs(records) do
		local source = project:File(record.fileId).doc:Apply(record.edits)
		project:UpdateFile(record.fileId, source)
	end

	print(project:File("A").source) -- log(1)
	```

	@param oldName string -- Global name to find.
	@param newName string -- Replacement name.
	@return { { fileId: string, edits: { Types.Edit } } } -- Edits grouped by file id. Files without matches are omitted.
	@within Project
]=]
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

--[=[
	Returns unused variable issues from every file. Each issue has a `fileId`.

	```lua
	local project = LewaParser.Project.new({
		A = [[
			local unused = 1
			return 1
		]],
	})

	local issues = project:UnusedVariables()
	print(#issues, issues[1].fileId) -- 1 A
	```

	@return { Types.Issue } -- Unused variable issues with `fileId`.
	@within Project
]=]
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

--[=[
	Returns combined unused-variable, shadowing and unreachable-code issues
	from every file. Each issue has a `fileId`.

	```lua
	local project = LewaParser.Project.new({
		A = [[
			local unused = 1
			return 1
		]],
	})

	local issues = project:Audit()
	print(#issues >= 1, issues[1].fileId) -- true A
	```

	@return { Types.Issue } -- Audit issues with `fileId`.
	@within Project
]=]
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
--[=[
	Runs active rules on every file. Issues keep file order and gain a `fileId`.
	With no options, the result is cached until `ParseAll` or `UpdateFile`.

	```lua
	local E = LewaParser.Enums
	local Rules = LewaParser.Rules

	local noPrint = Rules.define({
		id = "my.no-print",
		appliesTo = E.Expressions.Call,
		check = function(ctx, node)
			local callee = node.callee
			if callee.kind == E.Expressions.Global and callee.name == "print" then
				return { message = "avoid print", node = callee }
			end
			return nil
		end,
	})

	local project = LewaParser.Project.new({
		A = "print(1)",
		B = "print(2)",
	}, { rules = { noPrint } })

	local issues = project:RunRules()
	print(#issues, issues[1].fileId) -- 2 A
	```

	@param options Types.Options? -- Rules and packs to run, or `nil` to use the project options and cache the result.
	@return { Types.Issue } -- Issues from every file, each with `fileId`.
	@within Project
]=]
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
--[=[
	Fixes issues per file. Returns one record per changed file or failed fix,
	in file order: `{ fileId, source }` for a changed file, or
	`{ fileId, error }` when a fix fails. Files without issues are skipped.

	```lua
	local E = LewaParser.Enums
	local Rules = LewaParser.Rules

	local noPrint = Rules.define({
		id = "my.no-print",
		appliesTo = E.Expressions.Call,
		check = function(ctx, node)
			local callee = node.callee
			if callee.kind == E.Expressions.Global and callee.name == "print" then
				return { message = "avoid print", node = callee }
			end
			return nil
		end,
		fix = function(ctx, issue)
			return ctx:Replace(issue.node, "log")
		end,
	})

	local project = LewaParser.Project.new({
		A = "print(1)",
		B = "return 2",
	}, { rules = { noPrint } })

	local fixed = project:FixRules()
	print(#fixed, fixed[1].fileId, fixed[1].source) -- 1 A log(1)
	```

	@param issues { Types.Issue }? -- Issues to fix, or `nil` to fix all active issues.
	@param options Types.Options? -- Rules and packs used when issues are not passed.
	@return { FixRecord } -- Changed sources or errors per file.
	@within Project
]=]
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
--[=[
	Infers module export types and module-aware annotations for every file.
	Resolves require edges, including export-based cyclic requires. The result
	is cached until `ParseAll` or `UpdateFile` changes the project.

	```lua
	local project = LewaParser.Project.new({
		Config = "return { value = 1 }",
	})

	local types = project:InferTypes()
	print(types.Config.exportType.text) -- {value: number}
	```

	@return { [string]: Types.ModuleTypeInfo } -- Module type information by file id.
	@within Project
]=]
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
--[=[
	Returns the inferred export type for one file, or `nil` when no type is
	available or the id is unknown.

	```lua
	local project = LewaParser.Project.new({
		Config = "return { value = 1 }",
	})

	print(project:ModuleType("Config").text) -- {value: number}
	print(project:ModuleType("Unknown")) -- nil
	```

	@param id string -- File id.
	@return Types.InferredType? -- The inferred export type, or `nil`.
	@within Project
]=]
function PublicMethods:ModuleType(id: string): Types.InferredType?
	local types = self:InferTypes()
	local info = types[tostring(id)]
	if info == nil then
		return nil
	end
	return info.exportType
end

--[=[
	Returns code stats for each file and for the whole project.

	```lua
	local project = LewaParser.Project.new({
		A = "local a = 1 return a",
		B = "return 2",
	})

	local stats = project:Stats()
	print(stats.total.files, stats.files[1].id) -- 2 A
	```

	@return Types.ProjectStats -- Per-file stats in `files` and totals in `total`.
	@within Project
]=]
function PublicMethods:Stats(): Types.ProjectStats
	return Stats.compute(self.fileList)
end

--[=[
	Returns functions with the same text in two or more files. Whitespace is
	collapsed before comparing. Functions shorter than
	`options.duplicatesMinLength` (default `20`) are skipped.

	```lua
	local project = LewaParser.Project.new({
		A = [[
			local function same() return 1 + 2 end
			return same
		]],
		B = [[
			local function same() return 1 + 2 end
			return same
		]],
	})

	local groups = project:Duplicates()
	print(#groups) -- 1
	print(groups[1].message) -- identical function found in 2 files
	```

	@return { Types.DuplicateGroup } -- One group per duplicated function.
	@within Project
]=]
function PublicMethods:Duplicates(): { Types.DuplicateGroup }
	return Duplicates.compute(self.fileList, self.options, Enums)
end

-- Constructor ----------------------------------------------------------------

-- files: array of { id, source } or map { [id] = source }
-- options: { paths = { [normalizedPath] = fileId }, ignorePattern, indent,
--            duplicatesMinLength }
--[=[
	Creates a project from files and parses it immediately. `files` is an array
	of `{ id, source }` records or a map from id to source. Require edges are
	resolved right away.

	```lua
	local project = LewaParser.Project.new({
		Main = [[
			local Util = require(script.Parent.Util)
			Util.run()
		]],
		Util = "return { run = function() end }",
	})

	print(#project:Files()) -- 2
	print(project:File("Main").doc.ok) -- true
	```

	@param files { Types.FileInput } | { [string]: string } -- Array of `{ id, source }` records, or a map from id to source.
	@param options Types.Options? -- Parse options for every file. `paths` maps require paths to file ids and `duplicatesMinLength` sets the duplicate threshold.
	@return Project -- The new project with files parsed and require edges resolved.
	@within Project
]=]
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
--[=[
	Alias for `Project.new`. Parses the files in one call.

	```lua
	local project = LewaParser.Project.parse({ Main = "return 1" })
	print(#project:Files()) -- 1
	```

	@param files { Types.FileInput } | { [string]: string } -- Array of `{ id, source }` records, or a map from id to source.
	@param options Types.Options? -- Parse options for every file.
	@return Project -- The new project with files parsed and require edges resolved.
	@within Project
]=]
function Exposed.parse(files: { Types.FileInput } | { [string]: string }, options: Types.Options?): Project
	return Exposed.new(files, options)
end

return Exposed
