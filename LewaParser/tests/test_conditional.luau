local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local E = LewaParser.Enums

local suite = Harness.suite("conditional-bindings")
local P = LewaParser.Parse

-- Basic `if local` statement and scoping --------------------------------------
do
	local doc = P([[
local x = 1
if local x = 2 then
	print(x)
end
print(x)
]])
	suite:check(doc.ok, "if local parses")
	local outer = doc.root.statements[1].variables[1]
	local ifNode = doc.root.statements[2]
	local binding = ifNode.condition
	suite:eq(binding.kind, E.Expressions.ConditionalBinding, "if condition is binding")
	suite:eq(binding.name, "x", "binding name")
	suite:eq(binding.isConst, false, "local binding is not const")
	suite:eq(binding.value.value, 2, "binding initializer")
	suite:eq(binding.variable.kind, E.VariableKinds.Local, "binding variable kind")
	suite:eq(binding.variable.declaration, binding, "binding variable declaration")
	suite:eq(binding.variable.shadows, outer, "binding shadows outer")
	suite:eq(binding.variable.reads, 1, "binding read count")
	local bodyPrint = ifNode.thenBlock.statements[1].expression
	suite:eq(bodyPrint.args[1].kind, E.Expressions.Local, "body reference is local")
	suite:eq(bodyPrint.args[1].variable, binding.variable, "body resolves to binding")
	local afterPrint = doc.root.statements[3].expression
	suite:eq(afterPrint.args[1].variable, outer, "after block resolves to outer")
	suite:eq(outer.reads, 1, "outer read count")
	suite:eq(#doc:Find(E.Expressions.ConditionalBinding), 1, "find binding node")
	suite:eq(doc:Parent(binding), ifNode, "parent of binding")
end

-- `if const`, type annotation, and const-only reassignment rule --------------
do
	local doc = P([[
if const x: number = f() then
	x = 1
	x += 1
end
]])
	suite:check(doc.ok, "if const parses")
	local binding = doc.root.statements[1].condition
	suite:eq(binding.isConst, true, "const binding flag")
	suite:eq(binding.keyword, "const", "const keyword text")
	suite:eq(binding.variable.kind, E.VariableKinds.Const, "const variable kind")
	suite:eq(binding.variable.constant, true, "const variable flag")
	suite:eq(binding.type_.kind, E.Types.Name, "annotation type node")
	suite:eq(binding.type_.name, "number", "annotation type name")
	suite:eq(binding.variable.type_, binding.type_, "variable keeps annotation")
	suite:eq(binding.variable.location.begin.line, 0, "variable location line")
	suite:eq(binding.variable.location.begin.column, 9, "variable location column")
	suite:eq(binding.variable.constWrites, 2, "const write count")

	local issues = doc:RunRules()
	suite:eq(#issues, 2, "const reassignment issues")
	for _, issue in ipairs(issues) do
		suite:eq(issue.kind, E.Issues.ConstAssignment, "const issue kind")
		suite:eq(issue.reason, E.Reasons.Reassigned, "const issue reason")
		suite:eq(issue.name, "x", "const issue name")
		suite:eq(issue.ruleId, "luau.conditional-bindings.const-assignment", "const issue rule id")
		suite:eq(issue.severity, E.Severity.Error, "const issue severity")
		suite:check(issue.node.assignsConst == true, "assignment target marked")
	end
	suite:eq(doc:FixRules(), doc.source, "const rule has no automatic fix")
end

-- Local bindings may be reassigned; field writes on const values are allowed --
do
	local okDoc = P([[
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
	suite:check(okDoc.ok, "allowed reassignments parse")
	suite:eq(#okDoc:RunRules(), 0, "no const issues for local or field writes")
end

-- `elseif local` and independent branch scopes ---------------------------------
do
	local doc = P([[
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
	suite:check(doc.ok, "elseif local and else parse")
	local ifNode = doc.root.statements[1]
	local aBinding = ifNode.condition
	suite:eq(aBinding.name, "a", "first branch binding")
	suite:eq(#ifNode.elseIfs, 2, "two elseif branches")
	local bBranch = ifNode.elseIfs[1]
	local bBinding = bBranch.condition
	suite:eq(bBinding.name, "b", "second branch binding")
	suite:eq(bBinding.value.kind, E.Expressions.Global, "earlier binding not visible in later condition")
	suite:eq(bBinding.value.name, "a", "later condition sees outer a")
	suite:eq(bBranch.block.statements[1].expression.args[1].variable, bBinding.variable, "second block resolves b")
	local cBranch = ifNode.elseIfs[2]
	suite:eq(cBranch.condition.isConst, true, "elseif const supported")
	local elseRef = ifNode.elseBlock.statements[1].expression.args[1]
	suite:eq(elseRef.kind, E.Expressions.Global, "bindings not visible in else")
	suite:eq(elseRef.name, "a", "else sees outer a")
end

-- `while local` and `while const` ----------------------------------------------
do
	local doc = P([[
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
	suite:check(doc.ok, "while local and while const parse")
	local loop1 = doc.root.statements[1]
	local l1 = loop1.condition
	suite:eq(l1.kind, E.Expressions.ConditionalBinding, "while condition binding")
	suite:eq(l1.name, "line", "while binding name")
	suite:eq(loop1.body.statements[1].expression.args[1].variable, l1.variable, "while body resolves binding")
	local after1 = doc.root.statements[2].expression.args[1]
	suite:eq(after1.kind, E.Expressions.Global, "while binding not visible after loop")
	suite:eq(after1.name, "line", "after loop sees global line")
	local loop2 = doc.root.statements[3]
	suite:eq(loop2.condition.isConst, true, "while const flag")
	suite:eq(loop2.condition.variable.kind, E.VariableKinds.Const, "while const variable kind")
	local after2 = doc.root.statements[4].expression.args[1]
	suite:eq(after2.kind, E.Expressions.Global, "while const not visible after loop")
	local issues = doc:RunRules()
	suite:eq(#issues, 1, "one const issue in while")
	suite:eq(issues[1].kind, E.Issues.ConstAssignment, "while const body assignment reported")
end

-- Shadowing and outer initializer lookup --------------------------------------
do
	local doc = P([[
local x = { next = 1 }
while local x = x.next do
	print(x)
end
local function f(x)
	if local x = x + 1 then
		return x
	end
	return x
end
return f
]])
	suite:check(doc.ok, "shadowing initializer parses")
	local outer = doc.root.statements[1].variables[1]
	local loop = doc.root.statements[2]
	local binding = loop.condition
	suite:eq(binding.value.object.kind, E.Expressions.Local, "initializer reads outer local")
	suite:eq(binding.value.object.variable, outer, "initializer resolves outer variable")
	suite:eq(binding.variable.shadows, outer, "loop binding shadows outer")
	suite:eq(loop.body.statements[1].expression.args[1].variable, binding.variable, "loop body uses binding")
	local fn = doc.root.statements[3]
	local param = fn.func.parameters[1].variable
	local innerIf = fn.func.body.statements[1]
	local innerBinding = innerIf.condition
	suite:eq(innerBinding.value.left.variable, param, "initializer reads parameter")
	suite:eq(innerBinding.variable.shadows, param, "binding shadows parameter")
	suite:eq(innerIf.thenBlock.statements[1].values[1].variable, innerBinding.variable, "return uses binding")
	suite:eq(fn.func.body.statements[2].values[1].variable, param, "later return uses parameter")
end

-- `if local` expression --------------------------------------------------------
do
	local doc = P([[
local display = if local user = users[id] then user.name else "anonymous"
local label = if local admin = admins[id] then admin.title elseif local guest = guests[id] then guest.name else "unknown"
local elseRef = if local x = f() then x else x
]])
	suite:check(doc.ok, "if local expression parses")
	local first = doc.root.statements[1].values[1]
	suite:eq(first.kind, E.Expressions.IfElse, "if expression kind")
	suite:eq(first.condition.kind, E.Expressions.ConditionalBinding, "if expression condition binding")
	suite:eq(first.thenValue.kind, E.Expressions.Field, "then value uses binding")
	suite:eq(first.thenValue.object.variable, first.condition.variable, "then value resolves binding")
	suite:eq(first.elseValue.kind, E.Expressions.String, "else value literal")
	local second = doc.root.statements[2].values[1]
	suite:eq(#second.elseIfs, 1, "if expression elseif count")
	suite:eq(second.elseIfs[1].condition.kind, E.Expressions.ConditionalBinding, "if expression elseif binding")
	suite:eq(second.elseIfs[1].value.kind, E.Expressions.Field, "elseif value uses binding")
	suite:eq(second.elseIfs[1].value.object.variable, second.elseIfs[1].condition.variable, "elseif value resolves binding")
	local third = doc.root.statements[3].values[1]
	suite:eq(third.thenValue.variable, third.condition.variable, "then resolves binding")
	suite:eq(third.elseValue.kind, E.Expressions.Global, "else does not see binding")
	suite:eq(third.elseValue.name, "x", "else name")
end

-- `const` stays a contextual keyword -------------------------------------------
do
	local doc = P([[
if const then
	print(const)
end
while const do
	break
end
if const() then end
if const.field then end
if const ~= nil and const > 0 then end
local const = 1
if const then
	print(const)
end
]])
	suite:check(doc.ok, "const remains usable as a variable name")
	local if1 = doc.root.statements[1]
	suite:eq(if1.condition.kind, E.Expressions.Global, "if const is expression")
	suite:eq(if1.condition.name, "const", "if const reads variable const")
	local while1 = doc.root.statements[2]
	suite:eq(while1.condition.kind, E.Expressions.Global, "while const is expression")
	suite:eq(while1.condition.name, "const", "while const reads variable const")
	suite:eq(doc.root.statements[3].condition.kind, E.Expressions.Call, "if const() is call")
	suite:eq(doc.root.statements[4].condition.kind, E.Expressions.Field, "if const.field is field")
	suite:eq(doc.root.statements[5].condition.kind, E.Expressions.Binary, "if const ~= nil is binary")
	local localConst = doc.root.statements[6].variables[1]
	suite:eq(doc.root.statements[7].condition.variable, localConst, "local const resolves")
end

-- Type annotations and multiline forms ----------------------------------------
do
	local doc = P([[
if local x: { number } = items then
	print(x[1])
end
while const line: string? = reader:read() do
	print(line)
end
local v = if local x: number = f() then x + 1 else 0
]])
	suite:check(doc.ok, "typed conditional bindings parse")
	local ifNode = doc.root.statements[1]
	suite:eq(ifNode.condition.type_.kind, E.Types.Table, "table type annotation")
	local whileNode = doc.root.statements[2]
	suite:eq(whileNode.condition.type_.kind, E.Types.Optional, "optional type annotation")
	local ifExpr = doc.root.statements[3].values[1]
	suite:eq(ifExpr.condition.type_.name, "number", "expression binding annotation")
end

-- Initializer is the full expression, and the binding is not in scope there ----
do
	local doc = P([[
local x = 1
if local x = x and x > 0 then
	print(x)
end
]])
	suite:check(doc.ok, "compound-looking initializer parses")
	local binding = doc.root.statements[2].condition
	suite:eq(binding.kind, E.Expressions.ConditionalBinding, "still a binding")
	suite:eq(binding.value.kind, E.Expressions.Binary, "initializer is whole expression")
	suite:eq(binding.value.left.variable, doc.root.statements[1].variables[1], "initializer left reads outer")
	local rhs = binding.value.right
	suite:eq(rhs.left.variable, doc.root.statements[1].variables[1], "initializer right reads outer")
end

-- Analysis integration ---------------------------------------------------------
do
	local doc = P([[
if local value = f() then
	print(1)
end
if local used = g() then
	print(used)
end
]])
	local unused = doc:UnusedVariables()
	local byName = {}
	for _, issue in ipairs(unused) do
		byName[issue.name] = issue
	end
	suite:check(byName.value ~= nil, "unused conditional binding reported")
	suite:eq(byName.value.kind, E.Issues.UnusedVariable, "unused binding issue kind")
	suite:eq(byName.used, nil, "used binding not reported")
	local globals = {}
	for _, g in ipairs(doc:Globals()) do
		globals[g.name] = g
	end
	suite:eq(globals.f.reads, 1, "global initializer call counted")
	suite:eq(globals.print.reads, 2, "global body calls counted")
	suite:eq(globals.x, nil, "binding is not a global")

	local binding = doc.root.statements[1].condition
	local edits = doc:RenameVariable(binding.variable, "renamed")
	local renamed = doc:Apply(edits)
	suite:eq(renamed, "if local renamed = f() then\n\tprint(1)\nend\nif local used = g() then\n\tprint(used)\nend\n", "rename conditional binding")
	suite:check(P(renamed).ok, "renamed binding parses")
end

-- Unparse round trips -----------------------------------------------------------
do
	local samples = {
		"if local x = f() then\n    print(x)\nend",
		"if const x = f() then\n    print(x)\nelse\n    print(nil)\nend",
		"if local x = f() then\n    print(x)\nelseif local y = g() then\n    print(y)\nelseif const z = h() then\n    print(z)\nend",
		"while local line = reader:nextLine() do\n    print(line)\nend",
		"while const item = queue:pop() do\n    process(item)\nend",
		"local y = if local x = f() then x elseif local z = g() then z else 0",
		"if local x: number = f() then\n    return x\nend",
	}
	for i, source in ipairs(samples) do
		local doc = P(source)
		suite:check(doc.ok, "sample " .. i .. " parses")
		local first = doc:Unparse()
		local doc2 = P(first)
		suite:check(doc2.ok, "sample " .. i .. " unparsed parses")
		suite:eq(doc2:Unparse(), first, "sample " .. i .. " unparse stable")
	end
	local doc = P("if const x = f() then print(x) end")
	suite:eq(doc:Unparse(), "if const x = f() then\n    print(x)\nend", "const unparse canonical")
	local exprDoc = P("local y = if local x = f() then x else 0")
	suite:eq(exprDoc:Unparse(), "local y = if local x = f() then x else 0", "if expression unparse canonical")
end

-- Errors and recovery ------------------------------------------------------------
do
	local cases = {
		"if local then end",
		"if local x then end",
		"if local x = then end",
		"if const x = 1",
		"while local x = 1",
		"if local x, y = 1, 2 then end",
		"while const x = f() do",
		"local v = if local x = f() then x",
	}
	for i, source in ipairs(cases) do
		local doc = P(source)
		suite:eq(doc.ok, false, "invalid form " .. i .. " is an error")
	end
	local recovered = P("if local x = then\nlocal y = 1\nreturn y")
	suite:eq(recovered.ok, false, "broken binding not ok")
	local locals = recovered:Find(E.Statements.Local)
	suite:eq(#locals, 1, "recovery resumes after broken binding")
	suite:eq(locals[1].names[1], "y", "recovery parsed next local")
end

-- Built-in syntax can be disabled ------------------------------------------------
do
	local doc = P("if local x = 1 then print(x) end", { builtin = false })
	suite:eq(doc.ok, false, "builtin=false rejects conditional bindings")
	local normal = P("if x then print(x) end", { builtin = false })
	suite:eq(normal.ok, true, "builtin=false still parses base Luau")
	local empty = P("if const x = 1 then end", { builtin = false, rules = { LewaParser.Rules.define({
		id = "custom.noop",
		check = function() return nil end,
	}) } })
	suite:eq(empty.ok, false, "custom rules do not add conditional syntax")
end

assert(suite:report())
