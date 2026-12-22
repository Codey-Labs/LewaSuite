local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local Doc = Harness.loadFile("Doc")
local Unparser = Harness.loadFile("Unparser")
local Lexer = Harness.loadFile("Lexer")

local clock = os.clock

local function fmt(ms: number): string
	return string.format("%.4f ms", ms)
end

local function bench(name: string, iterations: number, fn)
	-- Warm up
	for _ = 1, math.min(50, iterations) do
		fn()
	end
	local start = clock()
	for _ = 1, iterations do
		fn()
	end
	local elapsed = (clock() - start) * 1000 / iterations
	print(string.format("%-42s %s  (%d iterations)", name, fmt(elapsed), iterations))
	return elapsed
end

local typical = [[
--!strict
local Players = game:GetService("Players")
local RunService = game:GetService("RunService")

export type Entity = {
	id: number,
	name: string,
	health: number,
	tags: { string },
}

local EntityModule = {}
EntityModule.__index = EntityModule

local entities: { [number]: Entity } = {}
local nextId = 0

function EntityModule.new(name: string, health: number?): Entity
	nextId += 1
	local self = setmetatable({
		id = nextId,
		name = name,
		health = health or 100,
		tags = {},
	}, EntityModule)
	entities[self.id] = self :: any
	return self
end

function EntityModule:damage(amount: number): number
	local before = self.health
	self.health = math.max(0, self.health - amount)
	if self.health <= 0 then
		self:destroy()
	elseif self.health < 25 then
		self.tags[#self.tags + 1] = "critical"
	end
	return before - self.health
end

function EntityModule:destroy()
	entities[self.id] = nil
	self.tags = {}
end

local function findByName(name: string): Entity?
	for _, entity in pairs(entities) do
		if entity.name == name then
			return entity
		end
	end
	return nil
end

local function tickAll(dt: number)
	for _, entity in entities do
		local regen = if entity.health < 100 then dt * 2 else 0
		entity.health = math.min(100, entity.health + regen)
		if entity.health <= 0 then
			continue
		end
		entity.tags = { entity.tags }
	end
end

RunService.Heartbeat:Connect(function(dt)
	tickAll(dt)
end)

local first = EntityModule.new("first")
first:damage(30)
print(findByName("first"), `health={first.health} count={#first.tags}`)

return EntityModule
]]

print("== source size ==", #typical, "bytes,", select(2, string.gsub(typical, "\n", "\n")) + 1, "lines")

local doc = LewaParser.Parse(typical)
assert(doc.ok, "typical parses cleanly")

local lexTime = bench("lex only (typical script)", 300, function()
	Lexer.tokenize(typical)
end)

local parseTime = bench("parse -> Doc (typical script)", 300, function()
	LewaParser.Parse(typical)
end)

local parseRaw = Harness.loadFile("Parser")
bench("parse raw (typical script)", 300, function()
	parseRaw.parse(typical)
end)

bench("Walk full tree (typical doc)", 500, function()
	doc:Walk(function() end)
end)

bench("Find Call (typical doc)", 500, function()
	doc:Find(LewaParser.Enums.Expressions.Call)
end)

bench("Unparse (typical doc)", 300, function()
	doc:Unparse()
end)

assert(#doc:TypeAnnotations() > 0, "typical doc has type annotations")
bench("TypeAnnotations (fresh doc)", 300, function()
	local d = LewaParser.Parse(typical)
	d:TypeAnnotations()
end)

local fresh = LewaParser.Parse(typical)
bench("Globals + Calls + Functions (fresh doc)", 300, function()
	local d = LewaParser.Parse(typical)
	d:Globals()
	d:Calls()
	d:Functions()
end)

local fresh2 = LewaParser.Parse(typical)
bench("UnusedVariables + Audit + Complexity", 300, function()
	local d = LewaParser.Parse(typical)
	d:UnusedVariables()
	d:Audit()
	d:Complexity()
end)

bench("Requires + RenameGlobal (fresh doc)", 300, function()
	local d = LewaParser.Parse(typical)
	d:Requires()
	d:RenameGlobal("print", "log")
end)

-- Tiny snippets in a hot loop.
local snippets = {
	"local x = 1",
	"print('hello', x + 1)",
	"local function f(a, b) return a + b end",
	"for i = 1, 10 do if i % 2 == 0 then print(i) end end",
	"local t = { a = 1, b = 2, [3] = 'x' }",
	"local ok = require(script.Parent.Util).run(1, 2, 3)",
}
local snip = 0
local tinyTime = bench("parse tiny snippet (avg of 6)", 3000, function()
	snip += 1
	local source = snippets[(snip % #snippets) + 1]
	LewaParser.Parse(source)
end)

-- Full project benchmark: 120 files of small modules.
local projectFiles = {}
for i = 1, 120 do
	local dep = if i > 1 then "local prev = require(script.Parent.Module" .. (i - 1) .. ")\n" else ""
	local src = dep
		.. "--!strict\nlocal Module" .. i .. " = {}\n\n"
		.. "export type Data" .. i .. " = { value: number, label: string? }\n\n"
		.. "function Module" .. i .. ".compute(input: number): number\n"
		.. "\tlocal total = input * " .. (i % 7 + 1) .. "\n"
		.. "\tfor step = 1, 3 do\n\t\ttotal += step\n\tend\n\treturn total\nend\n\n"
		.. "function Module" .. i .. ".describe(data: Data" .. i .. "): string\n"
		.. "\treturn `value {data.value} label {data.label or 'none'}`\n"
		.. "end\n\nreturn Module" .. i .. "\n"
	projectFiles[i] = { id = "Module" .. i, source = src }
end

local projectTime = bench("project parse 120 files", 10, function()
	local project = LewaParser.Project.new(projectFiles)
	project:Relations()
	project:Dependencies("Module120")
	project:TopoOrder()
end)

local proj = LewaParser.Project.new(projectFiles)
assert(#proj:Files() == 120)
bench("project graph queries (120 files)", 100, function()
	proj:Relations()
	proj:Cycles()
	proj:Impact("Module1")
	proj:Unused()
	proj:TopoOrder()
	proj:Orphans()
	proj:CommonDeps("Module50", "Module60")
	proj:Stats()
end)

print("")
print(string.format("lex typical: %s | parse typical: %s | parse tiny: %s | project 120: %s", fmt(lexTime), fmt(parseTime), fmt(tinyTime), fmt(projectTime)))

-- Generous assertions for a hot loop target (real target is lower).
assert(parseTime < 5, "typical parse must stay under 5 ms")
assert(tinyTime < 1, "tiny parse must stay under 1 ms")
assert(projectTime < 200, "120 file project parse must stay under 200 ms")
print("perf assertions passed")
