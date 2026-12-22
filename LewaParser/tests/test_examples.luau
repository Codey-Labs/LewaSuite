local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local E = LewaParser.Enums

local suite = Harness.suite("examples")

-- The style from the design discussion must work as written.
local code = [[
local function sum(list)
	local total = 0
	for _, value in ipairs(list) do
		total += value
	end
	return total
end
print(sum({ 1, 2, 3 }))
]]

local parser = LewaParser.new({ ignorePattern = "^_" })
local doc = parser:Parse(code)
suite:check(doc.ok, "example code parses")

local loops = 0
doc:Walk(function(node, parent, depth)
	if node.kind == E.Statements.ForIn then
		loops += 1
		suite:check(type(parent) == "table" and parent.kind ~= nil, "walk parent supplied")
		suite:eq(depth > 0, true, "walk depth supplied")
	end
end)
suite:eq(loops, 1, "walk found the loop")

local calls = doc:Find(E.Expressions.Call)
suite:eq(#calls, 3, "find calls by enum") -- ipairs, print, sum
suite:eq(doc:Find({ E.Statements.ForIn })[1].kind, E.Statements.ForIn, "find with array")
suite:check(doc:Is(calls[1], E.Expressions.Call), "Is helper")

-- Enums are symbols and print with a readable label.
suite:eq(tostring(E.Statements.For), 'Symbol("Statements.For")', "symbol tostring")
suite:eq(tostring(E.Confidence.Exact), 'Symbol("Confidence.Exact")', "confidence symbol label")
suite:eq(tostring(E.Issues.UnusedVariable), 'Symbol("Issues.UnusedVariable")', "issue symbol label")
suite:check(E.Statements.For ~= E.Expressions.Call, "symbols differ")
suite:eq(type(E.Statements.For), "userdata", "symbol type")

-- Unused variable method on a single doc.
local unusedDoc = LewaParser.Parse("local used = 1\nlocal declared = 2\nprint(used)")
local unused = unusedDoc:UnusedVariables()
suite:eq(#unused, 1, "unused variable found")
suite:eq(unused[1].name, "declared", "unused variable name")
suite:eq(unused[1].kind, E.Issues.UnusedVariable, "unused variable issue kind")
suite:eq(unused[1].severity, E.Severity.Warning, "unused variable severity")

-- Multi-file example.
local project = LewaParser.Project.new({
	{ id = "Main", source = "local Util = require(script.Parent.Util)\nUtil.run()" },
	{ id = "Util", source = "local Config = require(script.Parent.Config)\nreturn { run = function() return Config end }" },
	{ id = "Config", source = "return { value = 1 }" },
})
for _, edge in ipairs(project:Relations()) do
	suite:check(
		edge.confidence == E.Confidence.Exact or edge.confidence == E.Confidence.Unknown,
		"confidence is an enum"
	)
end
local relation = project:Relations()[1]
suite:eq(relation.from, "Main", "edge from")
suite:eq(relation.to, "Util", "edge to")
suite:eq(relation.confidence, E.Confidence.Exact, "edge confidence exact")
local shared = project:CommonDeps("Main", "Util")
suite:deepEq(shared, {}, "no shared deps")
local utilDeps = project:Dependencies("Util")
suite:deepEq(utilDeps, { "Config" }, "Util deps")

-- Hot comment mode.
local modeDoc = LewaParser.Parse("--!strict\n--!native\nreturn 1")
suite:eq(modeDoc.hotcomments[1].name, "strict", "hotcomment strict")

assert(suite:report())
