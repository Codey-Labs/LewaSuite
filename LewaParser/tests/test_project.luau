local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local E = LewaParser.Enums

local suite = Harness.suite("project")

local files = {
	{
		id = "Main",
		source = [[
local Util = require(script.Parent.Util)
local Config = require(script.Parent.Config)
local Shared = require(script.Parent.Shared)
local dead = require(script.Parent.Dead)
Util.run(Config.value)
print(Shared)
]],
	},
	{
		id = "Util",
		source = [[
local Config = require(script.Parent.Config)
local function run(v) return v + Config.value end
return { run = run }
]],
	},
	{ id = "Config", source = "return { value = 1 }" },
	{ id = "Shared", source = "return 42" },
	{ id = "Dead", source = "return true" },
	{ id = "Orphan", source = "return 1" },
}

local project = LewaParser.Project.new(files)
project:ParseAll()

-- Files
suite:eq(#project:Files(), 6, "file count")
suite:eq(project:File("Main").id, "Main", "file access")
suite:check(project:File("Main").doc.ok, "file doc ok")
suite:eq(project:File("Main").doc:Find(E.Statements.Local)[1].names[1], "Util", "file doc works")

-- Relations
local edges = project:Relations()
suite:eq(#edges, 5, "edge count")
local byFromTo = {}
for _, edge in ipairs(edges) do
	byFromTo[edge.from .. "->" .. tostring(edge.to)] = edge
end
local mainUtil = byFromTo["Main->Util"]
suite:check(mainUtil ~= nil, "Main->Util edge")
suite:eq(mainUtil.confidence, E.Confidence.Exact, "exact confidence")
suite:eq(mainUtil.kind, E.RequireKinds.Script, "script require kind")
suite:eq(mainUtil.path, "script.Parent.Util", "edge path")
suite:eq(mainUtil.raw, "script.Parent.Util", "edge raw")
suite:eq(mainUtil.line, 0, "edge line")
suite:check(byFromTo["Util->Config"] ~= nil, "Util->Config edge")

-- Dependencies and dependents
suite:deepEq(project:Dependencies("Main"), { "Util", "Config", "Shared", "Dead" }, "Main dependencies")
suite:deepEq(project:Dependencies("Util"), { "Config" }, "Util dependencies")
suite:deepEq(project:Dependents("Config"), { "Main", "Util" }, "Config dependents")
suite:deepEq(project:Dependents("Main"), {}, "Main dependents")

-- Orphans
suite:deepEq(project:Orphans(), { "Main", "Orphan" }, "orphans")

-- Common dependencies
suite:deepEq(project:CommonDeps("Main", "Util"), { "Config" }, "common deps Main Util")
suite:deepEq(project:CommonDeps("Main", "Shared"), {}, "common deps none")
suite:deepEq(project:CommonDeps({ "Main", "Util", "Shared" }), {}, "common deps array")

-- Impact
suite:deepEq(project:Impact("Config"), { "Main", "Util" }, "impact of Config")
suite:deepEq(project:Impact("Main"), {}, "impact of entry")

-- Topo order
local order = project:TopoOrder()
suite:eq(#order, 6, "topo order length")
local position = {}
for i, id in ipairs(order) do
	position[id] = i
end
suite:check(position.Config < position.Util, "Config before Util")
suite:check(position.Util < position.Main, "Util before Main")
suite:check(position.Shared < position.Main, "Shared before Main")
suite:check(position.Dead < position.Main, "Dead before Main")

-- Unused requires
local unused = project:Unused()
suite:eq(#unused, 1, "one unused require")
suite:eq(unused[1].target, "Dead", "unused require target")
suite:eq(unused[1].fileId, "Main", "unused require file")
suite:eq(unused[1].kind, E.Issues.UnusedRequiredModule, "unused require issue")

-- Stats
local stats = project:Stats()
suite:eq(#stats.files, 6, "stats per file")
suite:eq(stats.total.files, 6, "stats total files")
suite:check(stats.total.statements > 5, "stats statements counted")
suite:check(stats.files[1].id == "Main", "stats aligns to file order")

-- Cycles
do
	local p = LewaParser.Project.new({
		{ id = "A", source = "require(script.B)\nreturn 1" },
		{ id = "B", source = "require(script.A)\nreturn 2" },
		{ id = "C", source = "require(script.C)\nreturn 3" },
		{ id = "D", source = "return 4" },
	})
	local cycles = p:Cycles()
	suite:eq(#cycles, 2, "two cycles")
	local cycleSets = {}
	for _, cycle in ipairs(cycles) do
		local names = {}
		for _, id in ipairs(cycle) do
			names[id] = true
		end
		cycleSets[table.concat(cycle, ",")] = names
	end
	suite:check(cycleSets["A,B"] ~= nil, "A,B cycle")
	suite:check(cycleSets["C"] ~= nil, "self cycle")
	local topo = p:TopoOrder()
	suite:eq(#topo, 4, "topo with cycles still lists all files")
end

-- Paths map and string require
do
	local p = LewaParser.Project.new({
		{ id = "src/main", source = [[
local u = require(script.Parent.Util)
local c = require("cfg")
local g = require(game.ReplicatedStorage.Shared)
local dyn = require(name)
print(u, c, g, dyn)
]] },
		{ id = "src/util", source = "return {}" },
		{ id = "cfg", source = "return {}" },
		{ id = "shared", source = "return {}" },
	}, {
		paths = {
			["script.Parent.Util"] = "src/util",
			["game.ReplicatedStorage.Shared"] = "shared",
		},
	})
	local rel = p:Relations()
	suite:eq(#rel, 4, "four requires")
	local first = rel[1]
	suite:eq(first.to, "src/util", "paths map resolves")
	suite:eq(first.confidence, E.Confidence.Exact, "paths map confidence")
	local second = rel[2]
	suite:eq(second.kind, E.RequireKinds.String, "string require kind")
	suite:eq(second.to, "cfg", "string require target")
	suite:eq(second.confidence, E.Confidence.Exact, "string require confidence")
	local third = rel[3]
	suite:eq(third.kind, E.RequireKinds.Game, "game require kind")
	suite:eq(third.to, "shared", "game require via paths")
	local fourth = rel[4]
	suite:eq(fourth.kind, E.RequireKinds.Computed, "computed require kind")
	suite:eq(fourth.to, nil, "computed require no target")
	suite:eq(fourth.confidence, E.Confidence.Unknown, "computed require confidence")
	suite:eq(fourth.path, nil, "computed require no path")
end

-- Unresolved require has Unknown confidence and stays in relations
do
	local p = LewaParser.Project.new({
		{ id = "A", source = "local m = require(script.Parent.Missing)\nreturn m" },
	})
	local edge = p:Relations()[1]
	suite:eq(edge.to, nil, "missing target nil")
	suite:eq(edge.confidence, E.Confidence.Unknown, "missing target confidence")
	suite:eq(edge.path, "script.Parent.Missing", "missing target path kept")
	suite:eq(#p:Unused(), 0, "unresolved require not reported unused")
end

-- WaitForChild style and bracket access
do
	local p = LewaParser.Project.new({
		{ id = "Main", source = [[
local a = require(script.Parent:WaitForChild("Util"))
local b = require(script["Util"])
print(a, b)
]] },
		{ id = "Util", source = "return {}" },
	})
	local rel = p:Relations()
	suite:eq(#rel, 2, "two waitforchild requires")
	suite:eq(rel[1].path, "script.Parent.Util", "waitforchild path")
	suite:eq(rel[1].to, "Util", "waitforchild target")
	suite:eq(rel[2].path, "script.Util", "bracket path")
	suite:eq(rel[2].to, "Util", "bracket target")
end

-- Map form input
do
	local p = LewaParser.Project.new({
		A = "local b = require(script.B)\nreturn b",
		B = "return 1",
	})
	suite:eq(#p:Files(), 2, "map form file count")
	suite:eq(p:Relations()[1].to, "B", "map form edge")
end

-- RenameGlobal across files
do
	local p = LewaParser.Project.new({
		A = "print(1)",
		B = "print(2)",
		C = "return 3",
	})
	local result = p:RenameGlobal("print", "log")
	suite:eq(#result, 2, "rename global touches two files")
	local edited = p:Files()[1].doc:Apply(result[1].edits)
	suite:eq(edited, "log(1)", "rename global edit applied")
end

-- UnusedVariables and Audit across files
do
	local p = LewaParser.Project.new({
		A = "local unused = 1\nprint(1)",
		B = "local y = 2\nprint(y)",
	})
	local unused = p:UnusedVariables()
	suite:eq(#unused, 1, "project unused count")
	suite:eq(unused[1].name, "unused", "project unused name")
	suite:eq(unused[1].fileId, "A", "project unused file")
	local audit = p:Audit()
	suite:eq(#audit, 1, "project audit count")
	suite:eq(audit[1].fileId, "A", "project audit file")
end

-- Duplicate functions across files
do
	local p = LewaParser.Project.new({
		A = "local function compute(a, b)\n\treturn a * b + 1\nend\nreturn compute",
		B = "local function compute(a, b)\n  return a * b + 1\nend\nreturn compute",
		C = "local function other() return 9 end\nreturn other",
	})
	local dups = p:Duplicates()
	suite:eq(#dups, 1, "one duplicate group")
	suite:eq(dups[1].kind, E.Issues.DuplicateFunction, "duplicate issue kind")
	suite:eq(#dups[1].locations, 2, "duplicate locations")
end

-- RunRules and FixRules across files
do
	local noPrint = LewaParser.Rules.define({
		id = "test.project-no-print",
		title = "Avoid print",
		severity = E.Severity.Warning,
		appliesTo = E.Expressions.Call,
		check = function(_ctx, node)
			if node.callee.kind == E.Expressions.Global and node.callee.name == "print" then
				return { message = "avoid print", node = node.callee }
			end
			return nil
		end,
		fix = function(ctx, issue)
			return ctx:Replace(issue.node, "log")
		end,
	})
	local p = LewaParser.Project.new({
		A = "print(1)",
		B = "return 2",
		C = "print(3)\nprint(4)",
	}, { rules = { noPrint } })
	local issues = p:RunRules()
	suite:eq(#issues, 3, "project rules issue count")
	suite:eq(issues[1].fileId, "A", "project rule issue file A")
	suite:eq(issues[1].ruleId, "test.project-no-print", "project rule id attached")
	suite:eq(issues[2].fileId, "C", "project rule issue file C first")
	suite:eq(issues[3].fileId, "C", "project rule issue file C second")
	suite:check(p:RunRules() == issues, "project rule run is cached")

	local fixed = p:FixRules()
	suite:eq(#fixed, 2, "project fix skips files without issues")
	suite:eq(fixed[1].fileId, "A", "project fix file A")
	suite:eq(fixed[1].source, "log(1)", "project fix source A")
	suite:eq(fixed[2].fileId, "C", "project fix file C")
	suite:eq(fixed[2].source, "log(3)\nlog(4)", "project fix source C")

	local onlyA = p:FixRules({ issues[1] })
	suite:eq(#onlyA, 1, "project fix selected issues")
	suite:eq(onlyA[1].source, "log(1)", "project fix selected source")

	local none = p:FixRules({})
	suite:eq(#none, 0, "project fix with no issues")

	suite:eq(#p:RunRules({ builtin = false, rules = {} }), 0, "project rule option override")
end

-- Built-in rules run across files
do
	local p = LewaParser.Project.new({
		A = "if const x = 1 then x = 2 end",
		B = "if const y = 3 then y = 4 end",
		C = "return 1",
	})
	local issues = p:RunRules()
	suite:eq(#issues, 2, "project builtin rule count")
	suite:eq(issues[1].ruleId, "luau.conditional-bindings.const-assignment", "project builtin rule id")
	suite:eq(issues[1].fileId, "A", "project builtin rule file A")
	suite:eq(issues[2].fileId, "B", "project builtin rule file B")
	suite:eq(#p:RunRules({ builtin = false }), 0, "project builtin can be disabled")
end

-- Path
do
	local p = LewaParser.Project.new({
		{ id = "A", source = "require(script.B)\nrequire(script.C)\nreturn 1" },
		{ id = "B", source = "require(script.D)\nreturn 2" },
		{ id = "C", source = "require(script.D)\nreturn 3" },
		{ id = "D", source = "require(script.E)\nreturn 4" },
		{ id = "E", source = "return 5" },
	})
	suite:deepEq(p:Path("A", "D"), { "A", "B", "D" }, "path shortest chain")
	suite:deepEq(p:Path("A", "E"), { "A", "B", "D", "E" }, "path deep chain")
	suite:deepEq(p:Path("D", "E"), { "D", "E" }, "path direct")
	suite:deepEq(p:Path("A", "A"), { "A" }, "path same file")
	suite:eq(p:Path("E", "A"), nil, "path against edges is nil")
	suite:eq(p:Path("A", "Missing"), nil, "path missing target is nil")
	suite:eq(p:Path("Missing", "A"), nil, "path missing start is nil")
	suite:deepEq(project:Path("Main", "Config"), { "Main", "Config" }, "path on main project")

	local cyc = LewaParser.Project.new({
		{ id = "X", source = "require(script.Y)\nreturn 1" },
		{ id = "Y", source = "require(script.X)\nrequire(script.Z)\nreturn 2" },
		{ id = "Z", source = "return 3" },
	})
	suite:deepEq(cyc:Path("X", "Z"), { "X", "Y", "Z" }, "path through cycle")
	suite:eq(cyc:Path("Z", "X"), nil, "path unused cycle nil")
end

-- Find across files
do
	local found = project:Find(E.Statements.Return)
	suite:eq(#found, 6, "project find return count")
	suite:eq(found[1].fileId, "Util", "project find file order")
	suite:eq(found[1].node.kind, E.Statements.Return, "project find node kind")
	suite:eq(#project:Find({ E.Statements.Return, E.Expressions.String }), 6, "project find array of kinds")
	suite:eq(#project:Find(E.Statements.Local), 5, "project find local statements")
end

-- UpdateFile
do
	local p = LewaParser.Project.new({
		{ id = "A", source = "local b = require(script.B)\nprint(b)" },
		{ id = "B", source = "return 1" },
	})
	suite:deepEq(p:Dependencies("A"), { "B" }, "update initial deps")
	local bDoc = p:File("B").doc
	p:UpdateFile("A", "return 2")
	suite:deepEq(p:Dependencies("A"), {}, "update removes dep")
	suite:deepEq(p:Dependents("B"), {}, "update removes dependent")
	suite:eq(p:File("A").doc.source, "return 2", "update re-parses file")
	suite:check(p:File("B").doc == bDoc, "update reuses other docs")
	suite:eq(p:File("A").doc.ok, true, "update doc ok")

	p:UpdateFile("B", "local a = require(script.A)\nreturn a")
	suite:deepEq(p:Dependents("A"), { "B" }, "update adds dependent")
	suite:deepEq(p:Dependencies("B"), { "A" }, "update adds dependency")
	suite:eq(p:Files()[2].id, "B", "update keeps file order")

	p:UpdateFile("C", "return 3")
	suite:eq(#p:Files(), 3, "update adds new file")
	suite:eq(p:File("C").id, "C", "update new file accessible")
	suite:deepEq(p:Orphans(), { "B", "C" }, "update refreshes orphan list")

	local p2 = LewaParser.Project.new({ { id = "A", source = "if const x = 1 then x = 2 end" } })
	suite:eq(#p2:RunRules(), 1, "update cache initial rule issue")
	p2:UpdateFile("A", "return 1")
	suite:eq(#p2:RunRules(), 0, "update resets rule cache")
	p2:UpdateFile("A", "return 5")
	p2:ParseAll()
	suite:eq(p2:File("A").doc.source, "return 5", "update survives ParseAll")

	local m = LewaParser.Project.new({ A = "return 1", B = "return 2" })
	m:UpdateFile("A", "local b = require(script.B)\nreturn b")
	suite:deepEq(m:Dependencies("A"), { "B" }, "update on map form")
end

-- Module export types and module-aware inference ------------------------------
do
	local function variableAnnotation(info, name)
		for _, annotation in ipairs(info.annotations) do
			if annotation.variable ~= nil and annotation.variable.name == name and annotation.kind ~= E.TypeAnnotationKinds.Expression then
				return annotation
			end
		end
		return nil
	end

	local p = LewaParser.Project.new({
		{ id = "Util", source = [[
local Util = {}
function Util.add(a, b)
	return a + b
end
function Util.greet(name: string): string
	return "Hello " .. name
end
return Util
]] },
		{ id = "Main", source = [[
local Util = require(script.Parent.Util)
local total = Util.add(1, 2)
local message = Util.greet("Ada")
local label: string = "ready"
]] },
		{ id = "Forward", source = [[
export local f, g
function f()
	return 1
end
function g()
	return "two"
end
]] },
		{ id = "Direct", source = [[
export function double(value)
	return value * 2
end
]] },
		{ id = "UseDirect", source = [[
local Direct = require(script.Parent.Direct)
local result = Direct.double(21)
]] },
		{ id = "MathUtils", source = [[
export local count = 0
export const MAX_ITEMS = 10
export function double(value: number): number
	return value * 2
end
export function getCounter()
	return count
end
]] },
		{ id = "DoubleFn", source = [[
return function(value)
	return value * 2
end
]] },
		{ id = "UseDoubleFn", source = [[
local DoubleFn = require(script.Parent.DoubleFn)
local result = DoubleFn(21)
]] },
		{ id = "ForwardCall", source = [[
export local f, g
function f()
	return g()
end
function g()
	return 1
end
]] },
		{ id = "Multi", source = [[
export function values()
	return 1, "two", true
end
export local a, b, c = values()
]] },
		{ id = "UseMulti", source = [[
local Multi = require(script.Parent.Multi)
local x, y, z = Multi.values()
]] },
		{ id = "Uninit", source = "export local d" },
		{ id = "EntityModule", source = [[
local EntityModule = {}
EntityModule.__index = EntityModule

export type Entity = {
	health: number,
	damage: (self: Entity, amount: number) -> number,
}

function EntityModule.new(health: number): Entity
	local self = setmetatable({ health = health }, EntityModule)
	return self
end

function EntityModule:damage(amount: number): number
	self.health -= amount
	return self.health
end

return EntityModule
]] },
		{ id = "UseEntity", source = [[
local EntityModule = require(script.Parent.EntityModule)
local first = EntityModule.new(100)
local remaining = first:damage(30)
]] },
		{ id = "ReExport", source = [[
local B = require(script.B)
return B
]] },
		{ id = "B", source = "export const value = 42" },
	})

	local types = p:InferTypes()
	suite:eq(types.Util.exported, false, "manual return export flag")
	suite:eq(
		types.Util.exportType.text,
		"{add: (a: number, b: number) -> number, greet: (name: string) -> string}",
		"manual module export type"
	)
	suite:eq(variableAnnotation(types.Main, "label").inferred, false, "explicit annotations are combined")
	local utilAnnotation = variableAnnotation(types.Main, "Util")
	suite:check(utilAnnotation ~= nil, "require local inferred annotation")
	suite:eq(utilAnnotation.text, types.Util.exportType.text, "require local gets module type")
	suite:eq(variableAnnotation(types.Main, "total").text, "number", "required function call result number")
	suite:eq(variableAnnotation(types.Main, "message").text, "string", "required method result string")
	suite:eq(types.Forward.exported, true, "forward export flag")
	suite:eq(types.Forward.exportType.text, "{f: () -> number, g: () -> string}", "forward exported declarations")
	suite:eq(types.Direct.exportType.text, "{double: (value: number) -> number}", "direct export function type")
	suite:eq(variableAnnotation(types.UseDirect, "result").text, "number", "direct export call result")
	suite:eq(
		types.MathUtils.exportType.text,
		"{count: number, MAX_ITEMS: number, double: (value: number) -> number, getCounter: () -> number}",
		"export local const function module type"
	)
	suite:eq(types.ForwardCall.exportType.text, "{f: () -> number, g: () -> number}", "forward function call propagation")
	suite:eq(
		types.Multi.exportType.text,
		"{values: () -> (number, string, boolean), a: number, b: string, c: boolean}",
		"multi-return exported locals"
	)
	suite:eq(variableAnnotation(types.UseMulti, "x").text, "number", "multi-return caller first value")
	suite:eq(variableAnnotation(types.UseMulti, "y").text, "string", "multi-return caller second value")
	suite:eq(variableAnnotation(types.UseMulti, "z").text, "boolean", "multi-return caller third value")
	suite:eq(types.Uninit.exportType.text, "{d: nil}", "uninitialized export is nil")
	suite:check(string.find(types.EntityModule.exportType.text, "new: (health: number) -> Entity", 1, true) ~= nil, "class module export contains constructor")
	suite:check(string.find(types.EntityModule.exportType.text, "damage: (amount: number) -> number", 1, true) ~= nil, "class module export contains method")
	suite:eq(variableAnnotation(types.UseEntity, "first").text, "Entity", "required constructor keeps alias type")
	suite:eq(variableAnnotation(types.UseEntity, "remaining").text, "number", "required alias field method call type")
	suite:eq(types.DoubleFn.exportType.text, "(value: number) -> number", "manual function module type")
	suite:eq(variableAnnotation(types.UseDoubleFn, "result").text, "number", "manual function module call result")
	suite:eq(types.ReExport.exportType.text, "{value: number}", "re-exported module type")
	suite:eq(p:ModuleType("Util").text, types.Util.exportType.text, "ModuleType matches InferTypes")
	suite:eq(p:ModuleType("Missing"), nil, "ModuleType unknown id")
	suite:check(p:InferTypes() == types, "InferTypes result is cached")

	local cycle = LewaParser.Project.new({
		{ id = "Even", source = [[
local Odd = require("./Odd")
export function isEven(n)
	if n == 0 then
		return true
	end
	return Odd.isOdd(n - 1)
end
]] },
		{ id = "Odd", source = [[
local Even = require("./Even")
export function isOdd(n)
	if n == 0 then
		return false
	end
	return Even.isEven(n - 1)
end
]] },
	})
	local cycleTypes = cycle:InferTypes()
	suite:eq(#cycle:Cycles(), 1, "cyclic requires detected")
	suite:eq(cycleTypes.Even.exportType.text, "{isEven: (n: number) -> boolean}", "cyclic Even export type")
	suite:eq(cycleTypes.Odd.exportType.text, "{isOdd: (n: number) -> boolean}", "cyclic Odd export type")

	p:UpdateFile("MathUtils", "export const answer = 42")
	local updated = p:InferTypes()
	suite:check(updated ~= types, "UpdateFile resets type inference cache")
	suite:eq(updated.MathUtils.exportType.text, "{answer: number}", "updated module type")
	p:ParseAll()
	suite:check(p:InferTypes() ~= updated, "ParseAll resets type inference cache")
end

assert(suite:report())
