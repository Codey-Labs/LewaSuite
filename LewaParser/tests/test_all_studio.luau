-- LewaParser full test script.
-- 1. Put this code in a ModuleScript named "LewaParserTests" in ReplicatedStorage.
-- 2. Run this one line in the Studio command bar (press Cmd/Ctrl+Enter, or click Run):
--        print(require(game:GetService("ReplicatedStorage").LewaParserTests)())
-- Needs the LewaParser module in ReplicatedStorage.
local RS = game:GetService("ReplicatedStorage")

local function runSuite(root)
	local LewaParser = require(root)
	local E = LewaParser.Enums
	local Rules = LewaParser.Rules
	local P = LewaParser.Parse
	local Cursor = require(root.Parser.Cursor)
	local Factory = require(root.Parser.Factory)
	local T = require(root.Lexer.TokenKinds)
	local Calls = require(root.Analysis.Calls)

	local passed, failed = 0, {}
	local function check(name, cond)
		if cond then
			passed += 1
			print("  ok   " .. name)
		else
			table.insert(failed, name)
			print("  FAIL " .. name)
		end
	end
	local function eq(name, got, want)
		check(name .. " (got " .. tostring(got) .. ", want " .. tostring(want) .. ")", got == want)
	end
	local function same(name, got, want)
		local ok = type(got) == "table" and type(want) == "table" and #got == #want
		if ok then
			for i = 1, #want do
				if got[i] ~= want[i] then
					ok = false
					break
				end
			end
		end
		check(name, ok)
	end
	local function throws(name, fn)
		check(name, not pcall(fn))
	end

	print("== 1. Module and parse basics ==")
	-- 1. Module and parse basics --------------------------------------------
	eq("version", LewaParser.Version, "1.0.0")
	eq("symbol tostring", tostring(E.Statements.For), 'Symbol("Statements.For")')
	eq("symbol type", type(E.Statements.For), "userdata")
	check("symbols differ", E.Statements.For ~= E.Expressions.Call)
	eq("confidence label", tostring(E.Confidence.Exact), 'Symbol("Confidence.Exact")')

	local basic = P("local x = 1\nreturn x")
	check("basic parses", basic.ok)
	eq("token count", basic.tokenCount > 0, true)
	eq("root kind", basic.root.kind, E.Statements.Block)
	eq("local resolved", basic.root.statements[2].values[1].variable, basic.root.statements[1].variables[1])
	local broken = P("local a = = 2\nlocal b = 3")
	eq("broken not ok", broken.ok, false)
	check("broken has errors", #broken.errors >= 1)
	eq("recovery parses next local", broken.root.statements[2].names[1], "b")
	eq("lexer error not ok", P("local s = 'unterminated").ok, false)

	print("== 2. Doc helpers ==")
	-- 2. Doc helpers ---------------------------------------------------------
	local src = [[
--!strict
-- header
local x = 1
local unused = 2
local function add(a, b)
	local total = a + b
	return total
end
print(add(x, 3))
]]
	local doc = P(src)
	check("doc parses", doc.ok)
	eq("hotcomment name", doc.hotcomments[1].name, "strict")
	eq("comment count", #doc.comments, 2)
	local visited, sawLocal = 0, false
	doc:Walk(function(node, parent, depth)
		visited += 1
		if node.kind == E.Statements.Local and parent and parent.kind == E.Statements.Block and depth > 0 then
			sawLocal = true
		end
	end)
	check("walk visits nodes", visited > 10)
	check("walk gives parent and depth", sawLocal)
	local locals = doc:Find(E.Statements.Local)
	eq("find locals", #locals, 3)
	eq("find array of kinds", #doc:Find({ E.Statements.Local, E.Statements.LocalFunction }), 4)
	check("Is true", doc:Is(locals[1], E.Statements.Local))
	check("Is false", not doc:Is(locals[1], E.Statements.Assign))
	eq("parent of statement", doc:Parent(locals[1]), doc.root)
	eq("parent of root", doc:Parent(doc.root), nil)
	eq("text of node", doc:Text(locals[1]), "local x = 1")
	local round = doc:Unparse()
	local doc2 = P(round)
	check("unparsed reparses", doc2.ok)
	eq("unparse stable", doc2:Unparse(), round)
	eq("canonical format", P("local x:number=1\nreturn x+2"):Unparse(), "local x: number = 1\nreturn x + 2")
	eq("unparse single node", LewaParser.Unparse(P("local x = 1 + 2").root.statements[1].values[1]), "1 + 2")

	local atDoc = P("local x = 1\nprint(x + 2)")
	eq("At finds binary", atDoc:At(1, 8), atDoc:Find(E.Expressions.Binary)[1])
	eq("At at expression start", atDoc:At(1, 6).kind, E.Expressions.Local)
	eq("At out of range", atDoc:At(99, 0), nil)

	local parser = LewaParser.new({ ignorePattern = "^skip" })
	eq("parser default option", #parser:Parse("local skipMe = 1\nlocal nope = 2"):UnusedVariables(), 1)
	eq("parser call option override", #parser:Parse("local x = 1", { ignorePattern = "^x" }):UnusedVariables(), 0)
	eq("parse with parser", parser:Parse("local x = 1"):Unparse(), "local x = 1")

	print("== 3. Edits and rename ==")
	-- 3. Edits and rename ----------------------------------------------------
	local editDoc = P("local a = 1\nreturn a")
	local ret = editDoc.root.statements[2].values[1]
	local firstStmt = editDoc.root.statements[1]
	eq("replace edit", editDoc:Apply({ editDoc:Replace(ret, "a + 1") }), "local a = 1\nreturn a + 1")
	eq("insert before", editDoc:Apply({ editDoc:InsertBefore(firstStmt, "-- hi\n") }), "-- hi\nlocal a = 1\nreturn a")
	eq("insert after", editDoc:Apply({ editDoc:InsertAfter(firstStmt, "\n-- end") }), "local a = 1\n-- end\nreturn a")
	eq("remove edit", editDoc:Apply({ editDoc:Remove(editDoc.root.statements[2]) }), "local a = 1\n")
	local badEdit, errText = editDoc:Apply({ editDoc:Replace(ret, "x"), editDoc:Replace(ret, "y") })
	eq("overlapping edits rejected", badEdit, nil)
	check("overlap error text", errText ~= nil)
	eq("bad range rejected", editDoc:Apply({ { startIndex = 1, endIndex = 999, text = "x" } }), nil)

	local renameDoc = P("local value: number = 1\nlocal function helper(n: number)\n\treturn n + value\nend\nlocal other = value\nreturn helper(other)\n")
	local valueVar = renameDoc.root.statements[1].variables[1]
	eq("rename variable", renameDoc:Apply(renameDoc:RenameVariable(valueVar, "renamed")), "local renamed: number = 1\nlocal function helper(n: number)\n\treturn n + renamed\nend\nlocal other = renamed\nreturn helper(other)\n")
	local globDoc = P("print(1)\nprint(2)\nlocal x = 1\nprint(x)")
	local globEdits = globDoc:RenameGlobal("print", "log")
	eq("rename global edit count", #globEdits, 3)
	eq("rename global applied", globDoc:Apply(globEdits), "log(1)\nlog(2)\nlocal x = 1\nlog(x)")

	print("== 4. Analysis ==")
	-- 4. Analysis ------------------------------------------------------------
	local unusedDoc = P([[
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
	local byName = {}
	for _, issue in ipairs(unusedDoc:UnusedVariables()) do
		byName[issue.name] = issue
	end
	eq("used local not reported", byName.used, nil)
	eq("unused kind", byName.never.kind, E.Issues.UnusedVariable)
	eq("unused reason", byName.never.reason, E.Reasons.NeverRead)
	eq("assigned not used reason", byName.assigned.reason, E.Reasons.AssignedButNotUsed)
	eq("underscore ignored", byName._ignored, nil)
	eq("unused recursive function", byName.recursive.kind, E.Issues.UnusedFunction)
	eq("used function ok", byName.realUse, nil)

	local paramDoc = P("local function f(a, b, c)\n\treturn a + c\nend\nprint(f(1, 2, 3))")
	local paramIssues = paramDoc:UnusedVariables()
	eq("unused param count", #paramIssues, 1)
	eq("unused param name", paramIssues[1].name, "b")
	eq("unused param kind", paramIssues[1].kind, E.Issues.UnusedParameter)
	eq("ignore pattern empty", #P("local _x = 1", { ignorePattern = "" }):UnusedVariables(), 1)

	local globalsDoc = P("counter = 0\ncounter += 1\ncounter = counter + 1\nprint(counter)\nlabel = \"x\"\nlabel ..= \"y\"\n")
	local globals = {}
	for _, g in ipairs(globalsDoc:Globals()) do
		globals[g.name] = g
	end
	eq("global writes", globals.counter.writes, 3)
	eq("global reads", globals.counter.reads, 3)
	eq("global references", #globals.counter.references, 5)
	eq("global label writes", globals.label.writes, 2)
	eq("global print reads", globals.print.reads, 1)

	local fnDoc = P([[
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
	local fns = fnDoc:Functions()
	eq("function count", #fns, 5)
	local fnNames = {}
	for _, fn in ipairs(fns) do
		if fn.displayName then
			fnNames[fn.displayName] = true
		end
	end
	check("named function a", fnNames.a == true)
	check("named function t.g", fnNames["t.g"] == true)
	check("named function t:h", fnNames["t:h"] == true)
	local calls = fnDoc:Calls()
	eq("call count", #calls, 5)
	eq("callee name", Calls.calleeName(calls[1]), "a")
	eq("method callee name", Calls.calleeName(calls[4]), "t:g")
	eq("field callee name", Calls.calleeName(calls[5]), "t.g")

	local reqDoc = P([[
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
	local reqs = reqDoc:Requires()
	eq("require count", #reqs, 9)
	eq("script require path", reqs[1].path, "script.Parent.Util")
	eq("script require kind", reqs[1].kind, E.RequireKinds.Script)
	eq("game require kind", reqs[2].kind, E.RequireKinds.Game)
	eq("waitforchild path", reqs[3].path, "script.Thing")
	eq("bracket path", reqs[4].path, "script.Bracket")
	eq("string require kind", reqs[5].kind, E.RequireKinds.String)
	eq("computed require kind", reqs[6].kind, E.RequireKinds.Computed)
	eq("computed require path", reqs[6].path, nil)
	eq("paren path", reqs[7].path, "script.Parent")
	eq("path require kind", reqs[8].kind, E.RequireKinds.Path)
	eq("single global is computed", reqs[9].kind, E.RequireKinds.Computed)

	local auditDoc = P([[
local x = 1
local x = 2
local function f(x)
	return x
end
return x, f
]])
	local shadowIssues = 0
	for _, issue in ipairs(auditDoc:Audit()) do
		if issue.kind == E.Issues.ShadowedName then
			shadowIssues += 1
		end
	end
	check("shadow issues reported", shadowIssues >= 2)

	local unreachableDoc = P([[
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
	local unreachable = 0
	for _, issue in ipairs(unreachableDoc:Audit()) do
		if issue.kind == E.Issues.UnreachableCode then
			unreachable += 1
		end
	end
	eq("unreachable count", unreachable, 3)

	local complexity = P([[
local function f(n)
	local s = 0
	for i = 1, n do
		if i % 2 == 0 then
			s += i
		end
	end
	return s
end
]]):Complexity()
	eq("complexity functions", complexity.functions, 1)
	eq("complexity loops", complexity.loops, 1)
	eq("complexity branches", complexity.branches, 2)
	eq("complexity nesting", complexity.maxNesting, 3)
	eq("complexity statements", complexity.statements, 6)

	print("== 5. Conditional bindings ==")
	-- 5. Conditional bindings -----------------------------------------------
	local condDoc = P([[
local x = 1
if local x = 2 then
	print(x)
end
print(x)
]])
	check("if local parses", condDoc.ok)
	local outer = condDoc.root.statements[1].variables[1]
	local ifNode = condDoc.root.statements[2]
	local binding = ifNode.condition
	eq("binding kind", binding.kind, E.Expressions.ConditionalBinding)
	eq("binding name", binding.name, "x")
	eq("binding is local", binding.isConst, false)
	eq("binding value", binding.value.value, 2)
	eq("binding variable kind", binding.variable.kind, E.VariableKinds.Local)
	eq("binding declaration", binding.variable.declaration, binding)
	eq("binding shadows outer", binding.variable.shadows, outer)
	eq("body resolves binding", ifNode.thenBlock.statements[1].expression.args[1].variable, binding.variable)
	eq("after block resolves outer", condDoc.root.statements[3].expression.args[1].variable, outer)
	eq("find binding", #condDoc:Find(E.Expressions.ConditionalBinding), 1)
	eq("parent of binding", condDoc:Parent(binding), ifNode)

	local constDoc = P([[
if const x: number = f() then
	x = 1
	x += 1
end
]])
	check("if const parses", constDoc.ok)
	local cb = constDoc.root.statements[1].condition
	eq("const flag", cb.isConst, true)
	eq("const keyword", cb.keyword, "const")
	eq("const type name", cb.type_.name, "number")
	eq("const variable kind", cb.variable.kind, E.VariableKinds.Const)
	eq("const variable flag", cb.variable.constant, true)
	eq("const writes", cb.variable.constWrites, 2)
	local constIssues = constDoc:RunRules()
	eq("const issue count", #constIssues, 2)
	eq("const issue kind", constIssues[1].kind, E.Issues.ConstAssignment)
	eq("const issue reason", constIssues[1].reason, E.Reasons.Reassigned)
	eq("const issue name", constIssues[1].name, "x")
	eq("const issue rule id", constIssues[1].ruleId, "luau.conditional-bindings.const-assignment")
	eq("const issue severity", constIssues[1].severity, E.Severity.Error)
	eq("const target marked", constIssues[1].node.assignsConst, true)
	eq("const has no fix", constDoc:FixRules(), constDoc.source)

	local okWrites = P([[
if local x = f() then
	x = 1
	x += 1
end
if const t = {} then
	t.field = 1
	t[1] = 2
	local t = {}
	t = 3
end
while local item = q:pop() do
	item = nil
end
]])
	check("allowed writes parse", okWrites.ok)
	eq("no const issues for allowed writes", #okWrites:RunRules(), 0)

	local branchDoc = P([[
if local a = 1 then
	print(a)
elseif local b = a then
	print(b)
elseif const c = 3 then
	print(c)
else
	print(a)
end
]])
	check("elseif local parses", branchDoc.ok)
	local bDoc = branchDoc.root.statements[1]
	eq("first branch binding", bDoc.condition.name, "a")
	eq("two elseif branches", #bDoc.elseIfs, 2)
	local bBranch = bDoc.elseIfs[1]
	eq("later condition sees outer", bBranch.condition.value.kind, E.Expressions.Global)
	eq("later condition name", bBranch.condition.value.name, "a")
	eq("second block resolves b", bBranch.block.statements[1].expression.args[1].variable, bBranch.condition.variable)
	eq("elseif const", bDoc.elseIfs[2].condition.isConst, true)
	eq("else sees outer", bDoc.elseBlock.statements[1].expression.args[1].kind, E.Expressions.Global)

	local loopDoc = P([[
while local line = reader:nextLine() do
	print(line)
end
print(line)
while const item = queue:pop() do
	item = nil
	process(item)
end
print(item)
]])
	check("while local and const parse", loopDoc.ok)
	local while1 = loopDoc.root.statements[1]
	local while2 = loopDoc.root.statements[3]
	eq("while binding", while1.condition.kind, E.Expressions.ConditionalBinding)
	eq("while body resolves binding", while1.body.statements[1].expression.args[1].variable, while1.condition.variable)
	eq("not visible after while", loopDoc.root.statements[2].expression.args[1].kind, E.Expressions.Global)
	eq("while const flag", while2.condition.isConst, true)
	eq("while const issues", #loopDoc:RunRules(), 1)

	local shadowDoc = P([[
local x = { next = 1 }
while local x = x.next do
	print(x)
end
]])
	check("shadowing initializer parses", shadowDoc.ok)
	local loopBind = shadowDoc.root.statements[2].condition
	eq("initializer reads outer", loopBind.value.object.variable, shadowDoc.root.statements[1].variables[1])
	eq("binding shadows", loopBind.variable.shadows, shadowDoc.root.statements[1].variables[1])

	local exprDoc = P([[
local display = if local user = users[id] then user.name else "anonymous"
local label = if local admin = admins[id] then admin.title elseif local guest = guests[id] then guest.name else "unknown"
]])
	check("if expression parses", exprDoc.ok)
	local firstExpr = exprDoc.root.statements[1].values[1]
	eq("if expression kind", firstExpr.kind, E.Expressions.IfElse)
	eq("if expression condition kind", firstExpr.condition.kind, E.Expressions.ConditionalBinding)
	eq("then value resolves binding", firstExpr.thenValue.object.variable, firstExpr.condition.variable)
	eq("then value is field", firstExpr.thenValue.kind, E.Expressions.Field)
	eq("else value literal", firstExpr.elseValue.kind, E.Expressions.String)
	local secondExpr = exprDoc.root.statements[2].values[1]
	eq("if expression elseif count", #secondExpr.elseIfs, 1)
	eq("if expression elseif binding", secondExpr.elseIfs[1].condition.kind, E.Expressions.ConditionalBinding)
	eq("elseif value resolves", secondExpr.elseIfs[1].value.object.variable, secondExpr.elseIfs[1].condition.variable)

	local contextual = P([[
if const then
	print(const)
end
while const do
	break
end
if const() then end
if const.field then end
local const = 1
if const then
	print(const)
end
]])
	check("const stays contextual", contextual.ok)
	eq("if const reads variable", contextual.root.statements[1].condition.name, "const")
	eq("if const is global", contextual.root.statements[1].condition.kind, E.Expressions.Global)
	eq("while const reads variable", contextual.root.statements[2].condition.kind, E.Expressions.Global)
	eq("if const() is call", contextual.root.statements[3].condition.kind, E.Expressions.Call)
	eq("if const.field is field", contextual.root.statements[4].condition.kind, E.Expressions.Field)
	eq("local const resolves", contextual.root.statements[6].condition.variable, contextual.root.statements[5].variables[1])

	local typedDoc = P([[
if local x: { number } = items then
	print(x[1])
end
while const line: string? = reader:read() do
	print(line)
end
local v = if local x: number = f() then x + 1 else 0
]])
	check("typed bindings parse", typedDoc.ok)
	eq("table type annotation", typedDoc.root.statements[1].condition.type_.kind, E.Types.Table)
	eq("optional type annotation", typedDoc.root.statements[2].condition.type_.kind, E.Types.Optional)
	eq("expression annotation", typedDoc.root.statements[3].values[1].condition.type_.name, "number")

	local initDoc = P("local x = 1\nif local x = x and x > 0 then\n\tprint(x)\nend")
	check("whole initializer parses", initDoc.ok)
	local initBind = initDoc.root.statements[2].condition
	eq("initializer is binary", initBind.value.kind, E.Expressions.Binary)
	eq("initializer reads outer", initBind.value.left.variable, initDoc.root.statements[1].variables[1])

	local analysisCond = P([[
if local value = f() then
	print(1)
end
if local used = g() then
	print(used)
end
]])
	local condUnused = {}
	for _, issue in ipairs(analysisCond:UnusedVariables()) do
		condUnused[issue.name] = issue
	end
	check("unused binding reported", condUnused.value ~= nil)
	eq("used binding not reported", condUnused.used, nil)
	local condGlobals = {}
	for _, g in ipairs(analysisCond:Globals()) do
		condGlobals[g.name] = g
	end
	eq("global initializer counted", condGlobals.f.reads, 1)
	eq("global body call counted", condGlobals.print.reads, 2)
	eq("binding is not a global", condGlobals.value, nil)

	local renamedCond = analysisCond:Apply(analysisCond:RenameVariable(analysisCond.root.statements[1].condition.variable, "renamed"))
	eq("rename binding", string.find(renamedCond, "if local renamed = f() then", 1, true) ~= nil, true)
	check("renamed binding parses", P(renamedCond).ok)

	eq("const unparse canonical", P("if const x = f() then print(x) end"):Unparse(), "if const x = f() then\n    print(x)\nend")
	local exprUnparse = P("local y = if local x = f() then x elseif local z = g() then z else 0")
	check("if expression unparse reparse", P(exprUnparse:Unparse()).ok)
	eq("if expression unparse stable", P(exprUnparse:Unparse()):Unparse(), exprUnparse:Unparse())

	local invalidForms = {
		"if local then end",
		"if local x then end",
		"if local x = then end",
		"if const x = 1",
		"while local x = 1",
		"if local x, y = 1, 2 then end",
		"while const x = f() do",
		"local v = if local x = f() then x",
	}
	for i, bad in ipairs(invalidForms) do
		eq("invalid binding form " .. i, P(bad).ok, false)
	end
	local recoveredCond = P("if local x = then\nlocal y = 1\nreturn y")
	eq("broken binding not ok", recoveredCond.ok, false)
	eq("recovery resumes", #recoveredCond:Find(E.Statements.Local), 1)

	eq("builtin=false rejects bindings", P("if local x = 1 then print(x) end", { builtin = false }).ok, false)
	eq("builtin=false keeps base Luau", P("if x then print(x) end", { builtin = false }).ok, true)

	print("== 6. Rules, patterns, and packs ==")
	-- 6. Rules, patterns, and packs -----------------------------------------
	check("builtin packs exposed", type(Rules.builtin) == "table")
	check("named builtin pack exposed", Rules.packs.ConditionalBindings ~= nil)
	eq("builtin syntax resolved", Rules.resolve(nil).syntax[1].id, "luau.conditional-bindings.syntax")
	throws("rule needs id", function() Rules.define({}) end)
	throws("rule needs check", function() Rules.define({ id = "x" }) end)
	throws("pack needs id", function() Rules.pack({}) end)
	throws("feature needs a hook", function() Rules.pack({ id = "p", syntax = { { id = "s" } } }) end)

	local callRule = Rules.define({
		id = "demo.no-print",
		title = "Avoid print",
		severity = E.Severity.Warning,
		confidence = E.Confidence.Exact,
		appliesTo = E.Expressions.Call,
		check = function(ctx, node)
			if node.callee.kind == E.Expressions.Global and node.callee.name == "print" then
				return {
					kind = "demo.NoPrint",
					message = "avoid print",
					node = node.callee,
					data = { args = #node.args },
					text = ctx:Text(node),
					parentKind = ctx:Parent(node).kind,
					docOk = ctx.doc.ok,
					found = #ctx:Find(E.Expressions.Call),
					hasEnums = ctx.Enums == E,
				}
			end
			return nil
		end,
		fix = function(ctx, issue)
			return ctx:Replace(issue.node, "log")
		end,
	})
	local ruleDoc = P("print(1)\nprint(2)", { rules = { callRule } })
	local ruleIssues = ruleDoc:RunRules()
	eq("rule issue count", #ruleIssues, 2)
	eq("rule id attached", ruleIssues[1].ruleId, "demo.no-print")
	eq("rule title attached", ruleIssues[1].title, "Avoid print")
	eq("custom issue kind kept", ruleIssues[1].kind, "demo.NoPrint")
	eq("rule message kept", ruleIssues[1].message, "avoid print")
	eq("rule severity kept", ruleIssues[1].severity, E.Severity.Warning)
	eq("rule confidence kept", ruleIssues[1].confidence, E.Confidence.Exact)
	eq("rule location attached", ruleIssues[1].location.begin.line, 0)
	eq("ctx:Text", ruleIssues[1].text, "print(1)")
	eq("ctx:Parent", ruleIssues[1].parentKind, E.Statements.ExprStatement)
	eq("issue data kept", ruleIssues[1].data.args, 1)
	eq("ctx.doc", ruleIssues[1].docOk, true)
	eq("ctx:Find", ruleIssues[1].found, 2)
	eq("ctx.Enums", ruleIssues[1].hasEnums, true)
	check("default rule run cached", ruleDoc:RunRules() == ruleIssues)
	eq("option override disables configured rules", #ruleDoc:RunRules({ builtin = false }), 0)
	eq("rule edits collected", #Rules.edits(ruleDoc, ruleIssues), 2)
	eq("rule fix applied", ruleDoc:FixRules(), "log(1)\nlog(2)")
	check("fixed source parses", P("log(1)\nlog(2)").ok)
	eq("Rules.fix with explicit issues", Rules.fix(ruleDoc, ruleIssues), "log(1)\nlog(2)")

	local listRule = Rules.define({
		id = "demo.local-names",
		appliesTo = E.Statements.Local,
		check = function(_ctx, node)
			local out = {}
			for i, name in ipairs(node.names) do
				out[i] = { kind = "demo.LocalName", message = "local " .. name, name = name }
			end
			return out
		end,
	})
	local listIssues = P("local a, b = 1, 2\nlocal c = 3"):RunRules({ rules = { listRule } })
	eq("list issues count", #listIssues, 3)
	eq("list issue names", listIssues[1].name .. listIssues[2].name .. listIssues[3].name, "abc")
	eq("issue node defaults to visited node", listIssues[1].node.kind, E.Statements.Local)

	local visitedCount = 0
	local wildcardRule = Rules.define({
		id = "demo.count",
		check = function()
			visitedCount += 1
			return nil
		end,
	})
	P("local a = 1\nprint(a)"):RunRules({ builtin = false, rules = { wildcardRule } })
	check("wildcard rule visits all nodes", visitedCount > 5)

	local numberRule = Rules.define({
		id = "demo.big-number",
		appliesTo = Rules.pattern({
			kind = E.Expressions.Number,
			where = function(node)
				return node.value > 10
			end,
		}),
		check = function()
			return { message = "big number" }
		end,
	})
	eq("predicate rule matched", #P("local x = 1 + 20 + 300"):RunRules({ builtin = false, rules = { numberRule } }), 2)

	local pairRule = Rules.define({
		id = "demo.pair",
		appliesTo = { E.Expressions.Number, E.Expressions.String },
		check = function()
			return { message = "literal" }
		end,
	})
	eq("array appliesTo", #P("local x = 1 + 'a'"):RunRules({ builtin = false, rules = { pairRule } }), 2)

	local pdoc = P("local x = 5 + 'a'\nlocal y = x.field")
	local pNumber = pdoc:Find(E.Expressions.Number)[1]
	local pString = pdoc:Find(E.Expressions.String)[1]
	local pField = pdoc:Find(E.Expressions.Field)[1]
	local Pattern = Rules.Pattern
	check("pattern kind", Pattern.compile(E.Expressions.Number)(pNumber))
	eq("pattern kind rejects", Pattern.compile(E.Expressions.Number)(pString), false)
	check("pattern kind list", Pattern.compile({ kind = { E.Expressions.Number, E.Expressions.String } })(pString))
	check("pattern where", Pattern.compile({ kind = E.Expressions.Number, where = function(n) return n.value == 5 end })(pNumber))
	eq("pattern where rejects", Pattern.compile({ kind = E.Expressions.Number, where = function(n) return n.value == 6 end })(pNumber), false)
	check("pattern any", Pattern.any(E.Expressions.Number, E.Expressions.Bool)(pNumber))
	check("pattern all", Pattern.all(E.Expressions.Number, function(n) return n.value == 5 end)(pNumber))
	check("pattern field", Pattern.field("object", E.Expressions.Local)(pField))
	check("pattern negate", Pattern.negate(E.Expressions.Number)(pString))
	eq("pattern array", Pattern.compile({ E.Expressions.Number, E.Expressions.String })(pString), true)

	local questionFeature = {
		id = "demo.syntax.question",
		title = "Question prefix",
		parsePrefix = function(p)
			if not Cursor.at(p, T.Question) then
				return nil
			end
			local tok = Cursor.advance(p)
			local operand = p.ops.parseExpr(p, 0)
			return Factory.node(p, E.Expressions.Unary, tok, {
				op = E.UnaryOps.Length,
				operand = operand,
			})
		end,
	}
	eq("custom prefix off by default", P("local x = ?t").ok, false)
	local syntaxPack = Rules.pack({
		id = "demo.syntax-pack",
		title = "Demo syntax pack",
		syntax = { questionFeature },
	})
	local prefixDoc = P("local x = ?t\nif ?flag then print(x) end", { packs = { syntaxPack } })
	check("custom prefix parses with pack", prefixDoc.ok)
	local firstUnary = prefixDoc.root.statements[1].values[1]
	eq("custom prefix node kind", firstUnary.kind, E.Expressions.Unary)
	eq("custom prefix node op", firstUnary.op, E.UnaryOps.Length)
	eq("custom prefix in condition", prefixDoc.root.statements[2].condition.kind, E.Expressions.Unary)
	eq("custom prefix unparse", prefixDoc:Unparse(), "local x = #t\nif #flag then\n    print(x)\nend")
	local syntaxFor = Rules.syntaxFor({ packs = { syntaxPack } })
	eq("syntaxFor count", #syntaxFor, 2)
	eq("syntaxFor pack feature", syntaxFor[2].id, "demo.syntax.question")

	local unlessFeature = {
		id = "demo.syntax.unless",
		parseStatement = function(p)
			if not Cursor.atName(p, "unless") then
				return nil
			end
			local startTok = Cursor.advance(p)
			local condition = p.ops.parseExpr(p, 0)
			Cursor.expect(p, T.Then, "'then' after unless condition")
			local thenBlock = p.ops.parseBlock(p)
			Cursor.expect(p, T.End, "'end' to close unless")
			local negated = {
				kind = E.Expressions.Unary,
				op = E.UnaryOps.Not,
				operand = condition,
				startIndex = condition.startIndex,
				endIndex = condition.endIndex,
				location = condition.location,
			}
			return Factory.node(p, E.Statements.If, startTok, {
				condition = negated,
				thenBlock = thenBlock,
				elseIfs = {},
				elseBlock = nil,
			})
		end,
	}
	eq("custom statement off by default", P("unless x then print(1) end").ok, false)
	local customParser = LewaParser.new({
		syntax = { unlessFeature },
		packs = {
			Rules.pack({ id = "demo.unless-pack", syntax = { unlessFeature } }),
		},
	})
	local unlessDoc = customParser:Parse("unless ready then\n\tif local item = queue:pop() then\n\t\tprint(item)\n\tend\nend\n")
	check("custom statement composes with conditionals", unlessDoc.ok)
	local unlessIf = unlessDoc.root.statements[1]
	eq("unless becomes if", unlessIf.kind, E.Statements.If)
	eq("unless negates condition", unlessIf.condition.op, E.UnaryOps.Not)
	eq("nested conditional binding parsed", unlessIf.thenBlock.statements[1].kind, E.Statements.If)
	eq("rules run on custom syntax", type(unlessDoc:RunRules()), "table")
	local unlessReparse = P(unlessDoc:Unparse())
	check("unparsed unless output parses", unlessReparse.ok)
	eq("unparsed unless normalized", unlessReparse.root.statements[1].condition.op, E.UnaryOps.Not)

	local overridePack = Rules.pack({
		id = "demo.disable-conditionals",
		syntax = {
			{
				id = "luau.conditional-bindings.syntax",
				parseCondition = function()
					return nil
				end,
			},
		},
	})
	eq("feature override by id", P("if local x = 1 then print(x) end", { packs = { overridePack } }).ok, false)

	local staticRule = Rules.define({
		id = "demo.static-fix",
		appliesTo = E.Expressions.Number,
		check = function(ctx, node)
			if node.value == 1 then
				return { message = "replace one", edits = { ctx:Replace(node, "42") } }
			end
			return nil
		end,
	})
	local staticDoc = P("local x = 1 + 2")
	local staticIssues = staticDoc:RunRules({ rules = { staticRule } })
	eq("static fix issue", #staticIssues, 1)
	eq("issue edits applied", staticDoc:FixRules(staticIssues), "local x = 42 + 2")

	local insertRule = Rules.define({
		id = "demo.ctx-insert",
		appliesTo = E.Statements.Return,
		check = function(ctx, node)
			return { message = "wrap", edits = { ctx:InsertBefore(node, "-- before\n"), ctx:InsertAfter(node, "\n-- after") } }
		end,
	})
	eq("ctx insert edits", P("return 1"):FixRules(nil, { rules = { insertRule } }), "-- before\nreturn 1\n-- after")

	local removeRule = Rules.define({
		id = "demo.ctx-remove",
		appliesTo = E.Statements.ExprStatement,
		check = function(ctx, node)
			return { message = "remove", edits = { ctx:Remove(node) } }
		end,
	})
	eq("ctx remove edit", P("print(1)\nlocal x = 2"):FixRules(nil, { rules = { removeRule } }), "\nlocal x = 2")

	print("== 7. Multi-file projects ==")
	-- 7. Multi-file projects -------------------------------------------------
	local project = LewaParser.Project.new({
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
	})
	project:ParseAll()
	eq("project file count", #project:Files(), 6)
	eq("project File access", project:File("Main").id, "Main")
	check("project file doc", project:File("Main").doc.ok)
	eq("project file doc query", project:File("Main").doc:Find(E.Statements.Local)[1].names[1], "Util")

	local edges = project:Relations()
	eq("project edge count", #edges, 5)
	local byFromTo = {}
	for _, edge in ipairs(edges) do
		byFromTo[edge.from .. "->" .. tostring(edge.to)] = edge
	end
	local mainUtil = byFromTo["Main->Util"]
	check("project Main->Util edge", mainUtil ~= nil)
	eq("edge confidence", mainUtil.confidence, E.Confidence.Exact)
	eq("edge kind", mainUtil.kind, E.RequireKinds.Script)
	eq("edge path", mainUtil.path, "script.Parent.Util")
	eq("edge raw", mainUtil.raw, "script.Parent.Util")
	eq("edge line", mainUtil.line, 0)
	check("project Util->Config edge", byFromTo["Util->Config"] ~= nil)

	same("project dependencies", project:Dependencies("Main"), { "Util", "Config", "Shared", "Dead" })
	same("project Util dependencies", project:Dependencies("Util"), { "Config" })
	same("project dependents", project:Dependents("Config"), { "Main", "Util" })
	same("project no dependents", project:Dependents("Main"), {})
	same("project orphans", project:Orphans(), { "Main", "Orphan" })
	same("project common deps", project:CommonDeps("Main", "Util"), { "Config" })
	same("project no common deps", project:CommonDeps("Main", "Shared"), {})
	same("project common deps array", project:CommonDeps({ "Main", "Util", "Shared" }), {})
	same("project impact", project:Impact("Config"), { "Main", "Util" })
	same("project impact entry", project:Impact("Main"), {})

	local order = project:TopoOrder()
	eq("project topo length", #order, 6)
	local position = {}
	for i, id in ipairs(order) do
		position[id] = i
	end
	check("topo Config before Util", position.Config < position.Util)
	check("topo Util before Main", position.Util < position.Main)
	check("topo Shared before Main", position.Shared < position.Main)

	local unusedReq = project:Unused()
	eq("project unused require count", #unusedReq, 1)
	eq("project unused require target", unusedReq[1].target, "Dead")
	eq("project unused require file", unusedReq[1].fileId, "Main")
	eq("project unused require kind", unusedReq[1].kind, E.Issues.UnusedRequiredModule)

	local stats = project:Stats()
	eq("stats files", #stats.files, 6)
	eq("stats total files", stats.total.files, 6)
	check("stats statements", stats.total.statements > 5)
	eq("stats order", stats.files[1].id, "Main")

	local cycleProject = LewaParser.Project.new({
		{ id = "A", source = "require(script.B)\nreturn 1" },
		{ id = "B", source = "require(script.A)\nreturn 2" },
		{ id = "C", source = "require(script.C)\nreturn 3" },
		{ id = "D", source = "return 4" },
	})
	local cycles = cycleProject:Cycles()
	eq("project cycle count", #cycles, 2)
	local cycleText = {}
	for _, cycle in ipairs(cycles) do
		cycleText[table.concat(cycle, ",")] = true
	end
	check("project A,B cycle", cycleText["A,B"] == true)
	check("project self cycle", cycleText["C"] == true)
	eq("topo with cycles lists all files", #cycleProject:TopoOrder(), 4)

	local pathProject = LewaParser.Project.new({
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
	local pathRel = pathProject:Relations()
	eq("paths project require count", #pathRel, 4)
	eq("paths map resolves", pathRel[1].to, "src/util")
	eq("paths map confidence", pathRel[1].confidence, E.Confidence.Exact)
	eq("string require target", pathRel[2].to, "cfg")
	eq("string require kind", pathRel[2].kind, E.RequireKinds.String)
	eq("game require target", pathRel[3].to, "shared")
	eq("game require kind", pathRel[3].kind, E.RequireKinds.Game)
	eq("computed target nil", pathRel[4].to, nil)
	eq("computed confidence", pathRel[4].confidence, E.Confidence.Unknown)

	local missingProject = LewaParser.Project.new({
		{ id = "A", source = "local m = require(script.Parent.Missing)\nreturn m" },
	})
	local missingEdge = missingProject:Relations()[1]
	eq("missing target nil", missingEdge.to, nil)
	eq("missing target confidence", missingEdge.confidence, E.Confidence.Unknown)
	eq("missing target path kept", missingEdge.path, "script.Parent.Missing")
	eq("unresolved require not unused", #missingProject:Unused(), 0)

	local waitProject = LewaParser.Project.new({
		{ id = "Main", source = [[
local a = require(script.Parent:WaitForChild("Util"))
local b = require(script["Util"])
print(a, b)
]] },
		{ id = "Util", source = "return {}" },
	})
	local waitRel = waitProject:Relations()
	eq("waitforchild require count", #waitRel, 2)
	eq("waitforchild path", waitRel[1].path, "script.Parent.Util")
	eq("waitforchild target", waitRel[1].to, "Util")
	eq("bracket require path", waitRel[2].path, "script.Util")
	eq("bracket require target", waitRel[2].to, "Util")

	local mapProject = LewaParser.Project.new({
		A = "local b = require(script.B)\nreturn b",
		B = "return 1",
	})
	eq("map form file count", #mapProject:Files(), 2)
	eq("map form edge", mapProject:Relations()[1].to, "B")

	local renameProject = LewaParser.Project.new({
		A = "print(1)",
		B = "print(2)",
		C = "return 3",
	})
	local renameResult = renameProject:RenameGlobal("print", "log")
	eq("project rename touches two files", #renameResult, 2)
	eq("project rename applied", renameProject:Files()[1].doc:Apply(renameResult[1].edits), "log(1)")

	local auditProject = LewaParser.Project.new({
		A = "local unused = 1\nprint(1)",
		B = "local y = 2\nprint(y)",
	})
	local projectUnused = auditProject:UnusedVariables()
	eq("project unused count", #projectUnused, 1)
	eq("project unused name", projectUnused[1].name, "unused")
	eq("project unused file", projectUnused[1].fileId, "A")
	local projectAudit = auditProject:Audit()
	eq("project audit count", #projectAudit, 1)
	eq("project audit file", projectAudit[1].fileId, "A")

	local dupProject = LewaParser.Project.new({
		A = "local function compute(a, b)\n\treturn a * b + 1\nend\nreturn compute",
		B = "local function compute(a, b)\n  return a * b + 1\nend\nreturn compute",
		C = "local function other() return 9 end\nreturn other",
	})
	local dups = dupProject:Duplicates()
	eq("project duplicate groups", #dups, 1)
	eq("duplicate kind", dups[1].kind, E.Issues.DuplicateFunction)
	eq("duplicate locations", #dups[1].locations, 2)

	local condProject = LewaParser.Project.new({
		A = "if const limit = f() then\n\tlimit = 2\n\tprint(limit)\nend\nreturn 1",
	})
	eq("project file parses conditional binding", condProject:File("A").doc.ok, true)
	eq("project file const rule", #condProject:File("A").doc:RunRules(), 1)

	-- Project RunRules and FixRules
	local noPrint = Rules.define({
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
	local ruleProject = LewaParser.Project.new({
		A = "print(1)",
		B = "return 2",
		C = "print(3)\nprint(4)",
	}, { rules = { noPrint } })
	local ruleIssues = ruleProject:RunRules()
	eq("project rules issue count", #ruleIssues, 3)
	eq("project rule issue file A", ruleIssues[1].fileId, "A")
	eq("project rule id attached", ruleIssues[1].ruleId, "test.project-no-print")
	eq("project rule issue file C first", ruleIssues[2].fileId, "C")
	eq("project rule issue file C second", ruleIssues[3].fileId, "C")
	check("project rule run is cached", ruleProject:RunRules() == ruleIssues)

	local ruleFixed = ruleProject:FixRules()
	eq("project fix skips files without issues", #ruleFixed, 2)
	eq("project fix file A", ruleFixed[1].fileId, "A")
	eq("project fix source A", ruleFixed[1].source, "log(1)")
	eq("project fix file C", ruleFixed[2].fileId, "C")
	eq("project fix source C", ruleFixed[2].source, "log(3)\nlog(4)")

	local ruleOnlyA = ruleProject:FixRules({ ruleIssues[1] })
	eq("project fix selected issues", #ruleOnlyA, 1)
	eq("project fix selected source", ruleOnlyA[1].source, "log(1)")
	eq("project fix with no issues", #ruleProject:FixRules({}), 0)
	eq("project rule option override", #ruleProject:RunRules({ builtin = false, rules = {} }), 0)

	local builtinRuleProject = LewaParser.Project.new({
		A = "if const x = 1 then x = 2 end",
		B = "if const y = 3 then y = 4 end",
		C = "return 1",
	})
	local builtinRuleIssues = builtinRuleProject:RunRules()
	eq("project builtin rule count", #builtinRuleIssues, 2)
	eq("project builtin rule id", builtinRuleIssues[1].ruleId, "luau.conditional-bindings.const-assignment")
	eq("project builtin rule file A", builtinRuleIssues[1].fileId, "A")
	eq("project builtin rule file B", builtinRuleIssues[2].fileId, "B")
	eq("project builtin can be disabled", #builtinRuleProject:RunRules({ builtin = false }), 0)

	print("== 8. API expansions ==")
	-- 8. API expansions ----------------------------------------------------
	-- Rule options by id
	local optDoc = P("if const x = 1 then x = 2 end")
	eq("rule option false disables", #optDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = false } }), 0)
	eq("rule option off disables", #optDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = "off" } }), 0)
	check("rule option keeps syntax", P("if local x = 1 then print(x) end", { rules = { ["luau.conditional-bindings.const-assignment"] = false } }).ok)
	eq("rule option error severity", optDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = "error" } })[1].severity, E.Severity.Error)
	eq("rule option info severity", optDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = "info" } })[1].severity, E.Severity.Info)
	eq("rule option true keeps", #optDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = true } }), 1)
	local mixRule = Rules.define({
		id = "demo.mix",
		appliesTo = E.Expressions.Number,
		check = function()
			return { message = "num" }
		end,
	})
	local mixIssues = P("local x = 1", { rules = { mixRule, ["demo.mix"] = "error" } }):RunRules()
	eq("rule config mixed with array", mixIssues[1].severity, E.Severity.Error)
	throws("bad rule option throws", function()
		P("local x = 1"):RunRules({ rules = { ["demo.mix"] = "loud" } })
	end)

	-- Fix passes
	local bumpRule = Rules.define({
		id = "demo.bump",
		appliesTo = E.Expressions.Number,
		check = function(_ctx, node)
			if node.value < 3 then
				return { message = "too small" }
			end
			return nil
		end,
		fix = function(ctx, issue)
			return ctx:Replace(issue.node, tostring(issue.node.value + 1))
		end,
	})
	local bumpDoc = P("local x = 1", { builtin = false, rules = { bumpRule } })
	eq("single fix pass default", bumpDoc:FixRules(), "local x = 2")
	eq("two fix passes", bumpDoc:FixRules(nil, { builtin = false, rules = { bumpRule }, passes = 2 }), "local x = 3")
	eq("fix passes stop when stable", bumpDoc:FixRules(nil, { builtin = false, rules = { bumpRule }, passes = 10 }), "local x = 3")

	-- Context helpers
	local helperRule = Rules.define({
		id = "demo.helpers",
		appliesTo = E.Statements.Local,
		check = function(ctx, node)
			local children = ctx:Children(node)
			return {
				message = "local",
				inFunction = ctx:IsInside(node, E.Expressions.Function),
				ownKind = ctx:IsInside(node, E.Statements.Local),
				childCount = #children,
			}
		end,
	})
	local helperIssues = P("local x = 1\nlocal function f()\n\tlocal y = 2\nend"):RunRules({ builtin = false, rules = { helperRule } })
	eq("IsInside outside function", helperIssues[1].inFunction, false)
	eq("IsInside inside function", helperIssues[2].inFunction, true)
	eq("IsInside own kind", helperIssues[1].ownKind, true)
	eq("Children count", helperIssues[1].childCount, 1)

	-- Doc Shadowing and Unreachable
	local shadowDoc = P("local x = 1\ndo\n\tlocal x = 2\n\tprint(x)\nend\nreturn x")
	eq("shadowing count", #shadowDoc:Shadowing(), 1)
	eq("shadowing kind", shadowDoc:Shadowing()[1].kind, E.Issues.ShadowedName)
	check("shadowing cached", shadowDoc:Shadowing() == shadowDoc:Shadowing())
	local unreachableDoc = P("local function f()\n\treturn 1\n\tprint(2)\nend\nreturn f")
	eq("unreachable count", #unreachableDoc:Unreachable(), 1)
	eq("unreachable kind", unreachableDoc:Unreachable()[1].kind, E.Issues.UnreachableCode)
	check("unreachable cached", unreachableDoc:Unreachable() == unreachableDoc:Unreachable())

	-- Edits.format
	local fmtDoc = P("local x = 1")
	local fmtEdit = fmtDoc:Replace(fmtDoc:Find(E.Expressions.Number)[1], "42")
	eq("Edits.format", LewaParser.Edits.format(fmtEdit, fmtDoc.source), "- 1\n+ 42")
	eq("Doc:FormatEdit", fmtDoc:FormatEdit(fmtEdit), "- 1\n+ 42")
	local strEdit = P("return 'abcdefghij'")
	eq("Edits.format maxLength", strEdit:FormatEdit(strEdit:Replace(strEdit:Find(E.Expressions.String)[1], "'xyz'"), 4), "- 'abc...\n+ 'xyz...")

	-- Project:Path
	local pathGraph = LewaParser.Project.new({
		{ id = "A", source = "require(script.B)\nrequire(script.C)\nreturn 1" },
		{ id = "B", source = "require(script.D)\nreturn 2" },
		{ id = "C", source = "require(script.D)\nreturn 3" },
		{ id = "D", source = "require(script.E)\nreturn 4" },
		{ id = "E", source = "return 5" },
	})
	same("project path shortest", pathGraph:Path("A", "D"), { "A", "B", "D" })
	same("project path deep", pathGraph:Path("A", "E"), { "A", "B", "D", "E" })
	same("project path direct", pathGraph:Path("D", "E"), { "D", "E" })
	same("project path same file", pathGraph:Path("A", "A"), { "A" })
	eq("project path against edges", pathGraph:Path("E", "A"), nil)
	eq("project path missing target", pathGraph:Path("A", "Missing"), nil)
	eq("project path missing start", pathGraph:Path("Missing", "A"), nil)
	local cycPath = LewaParser.Project.new({
		{ id = "X", source = "require(script.Y)\nreturn 1" },
		{ id = "Y", source = "require(script.X)\nrequire(script.Z)\nreturn 2" },
		{ id = "Z", source = "return 3" },
	})
	same("project path through cycle", cycPath:Path("X", "Z"), { "X", "Y", "Z" })
	eq("project path unused cycle", cycPath:Path("Z", "X"), nil)

	-- Project:Find
	local findProject = LewaParser.Project.new({
		A = "local x = 1\nreturn x",
		B = "return 2",
		C = "return 3",
	})
	local returns = findProject:Find(E.Statements.Return)
	eq("project find count", #returns, 3)
	eq("project find file order", returns[1].fileId, "A")
	eq("project find node kind", returns[1].node.kind, E.Statements.Return)
	local numbers = findProject:Find({ E.Expressions.Number })
	eq("project find array count", #numbers, 3)

	-- Project:UpdateFile
	local updProject = LewaParser.Project.new({
		{ id = "A", source = "local b = require(script.B)\nprint(b)" },
		{ id = "B", source = "return 1" },
	})
	local oldBDoc = updProject:File("B").doc
	updProject:UpdateFile("A", "return 2")
	same("update removes deps", updProject:Dependencies("A"), {})
	same("update removes dependents", updProject:Dependents("B"), {})
	eq("update re-parses source", updProject:File("A").doc.source, "return 2")
	check("update reuses other doc", updProject:File("B").doc == oldBDoc)
	updProject:UpdateFile("B", "local a = require(script.A)\nreturn a")
	same("update adds dependents", updProject:Dependents("A"), { "B" })
	same("update adds deps", updProject:Dependencies("B"), { "A" })
	updProject:UpdateFile("C", "return 3")
	eq("update adds new file", #updProject:Files(), 3)
	same("update refreshes orphans", updProject:Orphans(), { "B", "C" })
	local updCache = LewaParser.Project.new({ { id = "A", source = "if const x = 1 then x = 2 end" } })
	eq("update initial rule issue", #updCache:RunRules(), 1)
	updCache:UpdateFile("A", "return 1")
	eq("update resets rule cache", #updCache:RunRules(), 0)

	local summary = "passed " .. passed .. ", failed " .. #failed
	if #failed > 0 then
		summary ..= "\nFAILED:\n- " .. table.concat(failed, "\n- ")
	end
	return summary
end

return function()
	local template = RS:FindFirstChild("LewaParser")
	assert(template ~= nil, "LewaParser was not found in ReplicatedStorage")
	local old = RS:FindFirstChild("LewaParserFullTest")
	if old then
		old:Destroy()
	end
	local root = template:Clone()
	root.Name = "LewaParserFullTest"
	root.Parent = RS
	local ok, result = pcall(runSuite, root)
	root:Destroy()
	if not ok then
		error("Test script crashed: " .. tostring(result), 0)
	end
	return result
end
