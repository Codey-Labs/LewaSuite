local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local E = LewaParser.Enums

local suite = Harness.suite("analysis")
local P = LewaParser.Parse

-- Unused variables -----------------------------------------------------------
do
	local doc = P([[
local used = 1
local never = 2
local assigned = 3
assigned = 4
local _ignored = 5
local function recursive(n)
	if n > 0 then
		return recursive(n - 1)
	end
	return 0
end
local function realUse() return 1 end
print(used, realUse())
]])
	local issues = doc:UnusedVariables()
	local byName = {}
	for _, issue in ipairs(issues) do
		byName[issue.name] = issue
	end
	suite:eq(byName.used, nil, "used local not reported")
	suite:eq(byName.never.kind, E.Issues.UnusedVariable, "unused local kind")
	suite:eq(byName.never.reason, E.Reasons.NeverRead, "unused local reason")
	suite:eq(byName.assigned.reason, E.Reasons.AssignedButNotUsed, "assigned local reason")
	suite:eq(byName._ignored, nil, "underscore local ignored")
	suite:eq(byName.recursive.kind, E.Issues.UnusedFunction, "recursive unused function")
	suite:eq(byName.realUse, nil, "used function not reported")
end

do
	local doc = P([[
local function f(a, b, c)
	return a + c
end
print(f(1, 2, 3))
]])
	local issues = doc:UnusedVariables()
	suite:eq(#issues, 1, "one unused param")
	suite:eq(issues[1].name, "b", "unused param name")
	suite:eq(issues[1].kind, E.Issues.UnusedParameter, "unused param kind")
end

do
	local doc = P("local _x = 1", { ignorePattern = "" })
	local issues = doc:UnusedVariables()
	suite:eq(#issues, 1, "empty ignore pattern flags underscore")
	local doc2 = P("local ignoreMe = 1", { ignorePattern = "^ignore" })
	suite:eq(#doc2:UnusedVariables(), 0, "custom ignore pattern")
end

do
	local doc = P([[
local x = 1
do
	local y = x
	print(y)
end
repeat
	local done = false
until done
local function closure()
	local outer = 10
	return function() return outer end
end
return closure
]])
	local names = {}
	for _, issue in ipairs(doc:UnusedVariables()) do
		names[issue.name] = issue
	end
	suite:eq(names.x, nil, "read in nested block counts")
	suite:eq(names.y, nil, "read of outer counts")
	suite:eq(names.done, nil, "repeat until condition counts as read")
	suite:eq(names.outer, nil, "closure read counts")
	suite:eq(names.closure, nil, "returned function used")
end

do
	local doc = P("local x = x")
	local outerGlobals = doc:Globals()
	suite:eq(outerGlobals[1].name, "x", "local x = x reads global x")
	suite:eq(outerGlobals[1].reads, 1, "global x read")
	local issues = doc:UnusedVariables()
	suite:eq(#issues, 1, "new x unused")
	suite:eq(issues[1].name, "x", "new x reported")
end

do
	local doc = P("for i = 1, 3 do print('x') end")
	local issues = doc:UnusedVariables()
	suite:eq(#issues, 1, "unused loop variable reported")
	suite:eq(issues[1].name, "i", "loop variable name")
	suite:eq(issues[1].kind, E.Issues.UnusedVariable, "loop variable issue kind")
end

-- Shadowing and audit --------------------------------------------------------
do
	local doc = P([[
local x = 1
local x = 2
local function f(x)
	return x
end
return x, f
]])
	local shadowed = {}
	for _, issue in ipairs(doc:Audit()) do
		if issue.kind == E.Issues.ShadowedName then
			shadowed[#shadowed + 1] = issue
		end
	end
	suite:check(#shadowed >= 2, "shadow issues reported")
	suite:eq(doc:Audit()[1].severity ~= nil, true, "audit issue has severity")
end

do
	local doc = P("local t = {}\nfunction t:method()\n\treturn self\nend\nreturn t")
	local shadow = 0
	for _, issue in ipairs(doc:Audit()) do
		if issue.kind == E.Issues.ShadowedName then
			shadow += 1
		end
	end
	suite:eq(shadow, 0, "implicit self is not a shadow issue")
	local unused = doc:UnusedVariables()
	local selfReported = false
	for _, issue in ipairs(unused) do
		if issue.name == "self" then
			selfReported = true
		end
	end
	suite:eq(selfReported, false, "implicit self is not unused")
end

-- Unreachable ----------------------------------------------------------------
do
	local doc = P([[
local function f()
	return 1
	print("no")
end
while true do
	break
	print("no2")
end
for _, v in ipairs({}) do
	continue
	print("no3")
end
local function g()
	return 1
end
]])
	local unreachable = {}
	for _, issue in ipairs(doc:Audit()) do
		if issue.kind == E.Issues.UnreachableCode then
			unreachable[#unreachable + 1] = issue
		end
	end
	suite:eq(#unreachable, 3, "three unreachable blocks")
	suite:eq(unreachable[1].severity, E.Severity.Warning, "unreachable severity")
end

-- Globals --------------------------------------------------------------------
do
	local doc = P([[
counter = 0
counter += 1
counter = counter + 1
print(counter)
label = "x"
label ..= "y"
]])
	local globals = {}
	for _, g in ipairs(doc:Globals()) do
		globals[g.name] = g
	end
	local counter = globals.counter
	suite:check(counter ~= nil, "counter global exists")
	suite:eq(counter.writes, 3, "counter write count")
	suite:eq(counter.reads, 3, "counter read count") -- compound read + RHS read + print read
	suite:eq(#counter.references, 5, "counter reference count")
	local label = globals.label
	suite:eq(label.writes, 2, "label writes")
	suite:eq(label.reads, 1, "label reads")
	suite:eq(globals.print.reads, 1, "print read")
	suite:eq(globals.print.writes, 0, "print write count")
end

-- Requires analysis ----------------------------------------------------------
do
	local doc = P([[
local a = require(script.Parent.Util)
local b = require(game.ReplicatedStorage.Config)
local c = require(script:WaitForChild("Thing"))
local d = require(script["Bracket"])
local e = require("some/module")
local f = require(name)
local g = require((script.Parent))
local h = require(ReplicatedStorage.Shared.Tools)
local i = require(workspace)
print(a, b, c, d, e, f, g, h, i)
]])
	local reqs = doc:Requires()
	suite:eq(#reqs, 9, "nine requires found")
	suite:eq(reqs[1].path, "script.Parent.Util", "req1 path")
	suite:eq(reqs[1].kind, E.RequireKinds.Script, "req1 kind")
	suite:eq(reqs[1].raw, "script.Parent.Util", "req1 raw")
	suite:eq(reqs[2].kind, E.RequireKinds.Game, "req2 kind")
	suite:eq(reqs[3].path, "script.Thing", "req3 waitforchild path")
	suite:eq(reqs[4].path, "script.Bracket", "req4 bracket path")
	suite:eq(reqs[5].kind, E.RequireKinds.String, "req5 string kind")
	suite:eq(reqs[5].path, "some/module", "req5 path")
	suite:eq(reqs[6].kind, E.RequireKinds.Computed, "req6 computed kind")
	suite:eq(reqs[6].path, nil, "req6 no path")
	suite:eq(reqs[6].raw, "name", "req6 raw")
	suite:eq(reqs[7].path, "script.Parent", "req7 parenthesized path")
	suite:eq(reqs[8].kind, E.RequireKinds.Path, "req8 path kind")
	suite:eq(reqs[8].path, "ReplicatedStorage.Shared.Tools", "req8 path")
	suite:eq(reqs[9].kind, E.RequireKinds.Computed, "req9 single global is computed")
	suite:eq(reqs[9].path, nil, "req9 no path")
end

-- Rename ---------------------------------------------------------------------
do
	local doc = P([[
local value: number = 1
local function helper(n: number)
	return n + value
end
local other = value
return helper(other)
]])
	local valueVar = doc.root.statements[1].variables[1]
	local edits = doc:RenameVariable(valueVar, "renamed")
	suite:eq(#edits, 3, "rename refs and decl")
	local out = doc:Apply(edits)
	suite:eq(out, "local renamed: number = 1\nlocal function helper(n: number)\n\treturn n + renamed\nend\nlocal other = renamed\nreturn helper(other)\n", "rename typed local output")
	local newDoc = P(out)
	suite:check(newDoc.ok, "renamed code parses")
end

do
	local doc = P([[
local function fact(n)
	if n <= 1 then return 1 end
	return n * fact(n - 1)
end
return fact(5)
]])
	local factVar = doc.root.statements[1].variable
	local edits = doc:RenameVariable(factVar, "factorial")
	local out = doc:Apply(edits)
	suite:check(string.find(out, "local function factorial(n)", 1, true) ~= nil, "function rename decl")
	suite:check(string.find(out, "factorial(n - 1)", 1, true) ~= nil, "function rename recursion")
	suite:check(string.find(out, "return factorial(5)", 1, true) ~= nil, "function rename call")
	suite:check(P(out).ok, "renamed recursive function parses")
end

do
	local doc = P("counter = 0\ncounter = counter + 1\nfunction counterFn() end\nreturn counterFn")
	local edits = doc:RenameGlobal("counter", "total")
	suite:eq(#edits, 3, "rename global counts assignment references")
	local edits2 = doc:RenameGlobal("counterFn", "baz")
	local out = doc:Apply(edits2)
	suite:check(string.find(out, "function baz() end", 1, true) ~= nil, "global function declaration rename")
	suite:check(string.find(out, "return baz", 1, true) ~= nil, "global function reference rename")
	suite:check(P(out).ok, "renamed global parses")
end

-- Edits validation -----------------------------------------------------------
do
	local doc = P("local a = 1")
	local first = doc.root.statements[1]
	local ok1 = doc:Apply({ doc:Replace(first, "local a = 2") })
	suite:eq(ok1, "local a = 2", "apply replace")
	local ok2 = doc:Apply({ doc:InsertAfter(first, "\nreturn a"), doc:InsertBefore(first, "-- top\n") })
	suite:eq(ok2, "-- top\nlocal a = 1\nreturn a", "apply multiple non overlapping")
	local bad = doc:Apply({ { startIndex = 0, endIndex = 1, text = "x" } })
	suite:eq(bad, nil, "bad range rejected")
	local bad2 = doc:Apply({ { startIndex = 1, endIndex = 999, text = "x" } })
	suite:eq(bad2, nil, "range past end rejected")
end

-- Locations and text ---------------------------------------------------------
do
	local src = "local x = 1\nlocal y = 2\nprint(x + y)\n"
	local doc = P(src)
	local printCall = doc:Find(E.Expressions.Call)[1]
	suite:eq(printCall.location.begin.line, 2, "call begin line")
	suite:eq(printCall.location.begin.column, 0, "call begin column")
	suite:eq(printCall.location.end_.line, 2, "call end line")
	suite:eq(printCall.location.end_.column, 12, "call end column")
	suite:eq(doc:Text(printCall), "print(x + y)", "call text")
	local xLocal = doc.root.statements[1].variables[1]
	suite:eq(xLocal.location.begin.line, 0, "var decl line")
	suite:eq(xLocal.location.begin.column, 6, "var decl column")
	suite:eq(doc:At(2, 7).kind, E.Expressions.Binary, "At finds binary")
	suite:eq(doc:At(2, 0).kind, E.Expressions.Global, "At at call start is deepest name")
	suite:eq(doc:At(100, 0), nil, "At out of range nil")
end

-- Errors and recovery --------------------------------------------------------
do
	local doc = P("local a = 1\nlocal b = = 2\nlocal c = 3\nfunction broken(\nlocal d = 4")
	suite:eq(doc.ok, false, "invalid doc not ok")
	suite:check(#doc.errors >= 2, "multiple errors recorded")
	local locals = doc:Find(E.Statements.Local)
	local names = {}
	for _, l in ipairs(locals) do
		names[l.names[1]] = true
	end
	suite:check(names.a, "a recovered")
	suite:check(names.c, "c recovered")
	suite:check(names.d, "d recovered")
	local errNodes = doc:Find(E.Statements.Error)
	suite:check(#errNodes >= 1, "error nodes present")
	local errorStmt = errNodes[1]
	suite:check(errorStmt.message ~= nil, "error node has message")
	suite:check(doc:Unparse() ~= nil, "unparse of broken doc does not throw")
end

do
	local doc = P("local s = 'unterminated")
	suite:eq(doc.ok, false, "lexer error makes doc not ok")
	suite:check(#doc.errors >= 1, "lexer error present")
end

-- Comments and hotcomments ---------------------------------------------------
do
	local doc = P([[
--!strict
--!optimize 2
-- plain
--!unknownflag
local x = 1
--[==[ long ]==]
return x
]])
	suite:eq(doc.ok, true, "comment doc ok")
	local hot = {}
	for _, h in ipairs(doc.hotcomments) do
		hot[h.name] = h.value
	end
	suite:eq(hot.strict, nil, "strict hotcomment")
	suite:check(doc.hotcomments[1].name == "strict", "strict name")
	suite:eq(hot.optimize, "2", "optimize value")
	suite:eq(hot.unknownflag, nil, "unknown flag hotcomment")
	suite:check(doc.hotcomments[3].name == "unknownflag", "unknown flag recorded")
	suite:eq(#doc.comments, 5, "all comments captured")
end

-- Config and reuse -----------------------------------------------------------
do
	local parser = LewaParser.new({ ignorePattern = "^skip" })
	local doc = parser:Parse("local skipMe = 1\nlocal nope = 2")
	suite:eq(#doc:UnusedVariables(), 1, "parser default options used")
	local doc2 = parser:Parse("local x = 1", { ignorePattern = "^x" })
	suite:eq(#doc2:UnusedVariables(), 0, "call options override defaults")
end

-- Functions and Calls analysis -----------------------------------------------
do
	local doc = P([[
local function a() end
local b = function() end
local t = { f = function() end }
function t.g() end
function t:h() end
a()
b()
t.f()
t:g()
t.g()
]])
	local fns = doc:Functions()
	suite:eq(#fns, 5, "five function expressions")
	local names = {}
	for _, fn in ipairs(fns) do
		if fn.displayName then
			names[fn.displayName] = true
		end
	end
	suite:check(names.a, "a named")
	suite:check(names["t.g"], "t.g named")
	suite:check(names["t:h"], "t:h named")
	local calls = doc:Calls()
	suite:eq(#calls, 5, "five calls")
	local Calls = Harness.loadFile("Analysis/Calls")
	suite:eq(Calls.calleeName(calls[1]), "a", "callee a")
	suite:eq(Calls.calleeName(calls[4]), "t:g", "callee t:g")
	suite:eq(Calls.calleeName(calls[5]), "t.g", "callee t.g")
end

assert(suite:report())
