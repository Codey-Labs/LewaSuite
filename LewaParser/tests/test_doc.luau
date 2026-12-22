local Harness = require("./harness")
local Doc = Harness.loadFile("Doc")
local Unparser = Harness.loadFile("Unparser")
local E = Harness.loadFile("Enums")

local suite = Harness.suite("doc")

local src = [[
-- header
--!strict
local x = 1
local unused = 2
local function add(a, b)
	local total = a + b
	return total
end
print(add(x, 3))
do
	local x = 5
	print(x)
end
]]

local doc = Doc.new(src)
suite:check(doc.ok, "doc ok")
suite:eq(tostring(doc.root.kind), tostring(E.Statements.Block), "root kind")
suite:eq(#doc.hotcomments, 1, "hotcomment count")
suite:eq(doc.hotcomments[1].name, "strict", "hotcomment name")
suite:eq(#doc.comments, 2, "comment count")

-- Walk
local visited = 0
local sawLocal = false
doc:Walk(function(node, parent, depth)
	visited += 1
	if node.kind == E.Statements.Local and parent and parent.kind == E.Statements.Block then
		sawLocal = true
	end
end)
suite:check(visited > 10, "walk visits nodes")
suite:check(sawLocal, "walk gives parent and visits statements")

-- Find
local locals = doc:Find(E.Statements.Local)
suite:eq(#locals, 4, "find locals")
local calls = doc:Find(E.Expressions.Call)
suite:eq(#calls, 3, "find calls")
local multi = doc:Find({ E.Statements.Local, E.Statements.LocalFunction })
suite:eq(#multi, 5, "find array of kinds")

-- Parent and Is
local firstLocal = locals[1]
suite:check(doc:Is(firstLocal, E.Statements.Local), "Is true")
suite:check(not doc:Is(firstLocal, E.Statements.Assign), "Is false")
suite:eq(doc:Parent(firstLocal), doc.root, "parent of top-level statement")
suite:eq(doc:Parent(doc.root), nil, "parent of root")

-- At and Text
local atLine = doc:At(2, 2) -- inside `local x = 1`
suite:eq(atLine.kind, E.Statements.Local, "At finds local statement")
suite:eq(doc:Text(firstLocal), "local x = 1", "Text returns node source")
suite:eq(doc:Text(firstLocal.variables[1].declaration), "local x = 1", "Text on declaration")

-- Type annotation nodes participate in walks and Find
do
	local typed = Doc.new("local x: { n: number } = { n = 1 }\nfor i: number = 1, 3 do print(i) end\nfor k: string, v: number? in pairs({}) do print(k, v) end")
	suite:check(typed.ok, "typed walk doc parses")
	local typeNames = {}
	for _, node in ipairs(typed:Find(E.Types.Name)) do
		typeNames[#typeNames + 1] = node.name
	end
	suite:eq(table.concat(typeNames, ","), "number,number,string,number", "find type annotations in locals and loops")
	local localDoc = Doc.new("local x: number = 1")
	local typeNode = localDoc:Find(E.Types.Name)[1]
	suite:check(typeNode ~= nil, "local type annotation found by Find")
	suite:eq(localDoc:Parent(typeNode), localDoc.root.statements[1], "local type annotation parent")
end

-- TypeAnnotations extraction -------------------------------------------------
do
	local src = [[
type Alias = { n: number }

local x: string = "a"
local function greet(person: string, times: number, ...: boolean): string
	for i: number = 1, times do
		print(i)
	end
	for key: string, value: { n: number }? in pairs({}) do
		print(key, value)
	end
	return person
end

local y = (x :: string) :: number
if local bound: number = 1 then
	print(bound)
end

declare flag: boolean
declare function abs(n: number): number
]]
	local typedDoc = Doc.new(src, { allowDeclarationSyntax = true })
	suite:check(typedDoc.ok, "type annotations doc parses")
	local items = typedDoc:TypeAnnotations()
	suite:eq(#items, 15, "type annotation count")
	suite:check(typedDoc:TypeAnnotations() == items, "type annotations cached")
	local K = E.TypeAnnotationKinds
	local expected = {
		{ K.TypeAlias, "Alias", "{ n: number }" },
		{ K.Local, "x", "string" },
		{ K.Parameter, "person", "string" },
		{ K.Parameter, "times", "number" },
		{ K.Vararg, "...", "boolean" },
		{ K.Return, "greet", "string" },
		{ K.LoopVariable, "i", "number" },
		{ K.LoopVariable, "key", "string" },
		{ K.LoopVariable, "value", "{ n: number }?" },
		{ K.Cast, nil, "string" },
		{ K.Cast, nil, "number" },
		{ K.ConditionalBinding, "bound", "number" },
		{ K.Declare, "flag", "boolean" },
		{ K.Parameter, "n", "number" },
		{ K.Return, "abs", "number" },
	}
	for i = 1, #expected do
		local item = items[i]
		local want = expected[i]
		suite:eq(item.kind, want[1], "type annotation kind " .. i)
		suite:eq(item.name, want[2], "type annotation name " .. i)
		suite:eq(item.text, want[3], "type annotation text " .. i)
	end
	suite:eq(items[2].variable.name, "x", "local annotation variable link")
	suite:eq(items[2].variable.type_, items[2].type_, "local annotation shares type node")
	suite:eq(items[2].owner, typedDoc.root.statements[2], "local annotation owner")
	suite:eq(items[3].variable.name, "person", "parameter annotation variable link")
	suite:eq(items[3].owner.kind, E.Expressions.Function, "parameter annotation owner")
	suite:eq(items[5].variable, nil, "vararg annotation has no variable")
	suite:eq(items[10].owner.kind, E.Expressions.TypeCast, "cast annotation owner")
	suite:eq(items[12].variable.name, "bound", "conditional binding variable link")
	suite:eq(items[12].owner.kind, E.Expressions.ConditionalBinding, "conditional binding owner")
	suite:eq(items[1].owner.kind, E.Statements.TypeAlias, "alias annotation owner")
	suite:eq(items[13].owner.kind, E.Statements.Declare, "declare annotation owner")
	suite:eq(#Doc.new("local plain = 1"):TypeAnnotations(), 0, "unannotated locals are not inferred")
end

do
	local extra = Doc.new([[
local anon = function(value: number?): string
	return tostring(value)
end

declare function variadic(a: number, ...: string): boolean

if local first = 1 then
	print(first)
elseif const second: {
	n: number,
} = f() then
	print(second)
end

while const item: number? = nextItem() do
	print(item)
end
]], { allowDeclarationSyntax = true })
	suite:check(extra.ok, "extra type annotation forms parse")
	local items = extra:TypeAnnotations()
	suite:eq(#items, 7, "extra type annotation count")
	local K = E.TypeAnnotationKinds
	suite:eq(items[1].kind, K.Parameter, "anonymous function parameter kind")
	suite:eq(items[1].text, "number?", "anonymous function parameter text")
	suite:eq(items[2].kind, K.Return, "anonymous function return kind")
	suite:eq(items[2].name, nil, "anonymous function return has no name")
	suite:eq(items[2].text, "string", "anonymous function return text")
	suite:eq(items[3].kind, K.Parameter, "declared function parameter kind")
	suite:eq(items[4].kind, K.Vararg, "declared function vararg kind")
	suite:eq(items[4].name, "...", "declared function vararg name")
	suite:eq(items[4].text, "string", "declared function vararg text")
	suite:eq(items[5].kind, K.Return, "declared function return kind")
	suite:eq(items[5].name, "variadic", "declared function return name")
	suite:eq(items[6].kind, K.ConditionalBinding, "elseif conditional binding kind")
	suite:eq(items[6].name, "second", "elseif conditional binding name")
	suite:check(string.find(items[6].text, "\n", 1, true) ~= nil, "multiline annotation text keeps newline")
	suite:eq(items[6].variable.name, "second", "elseif conditional binding variable link")
	suite:eq(items[7].kind, K.ConditionalBinding, "while conditional binding kind")
	suite:eq(items[7].name, "item", "while conditional binding name")
	suite:eq(items[7].text, "number?", "while conditional binding text")
end

-- Inferred type annotations (opt-in) -----------------------------------------
do
	local plain = Doc.new("local x = 1")
	suite:eq(#plain:TypeAnnotations(), 0, "inference off by default")
	suite:eq(#plain:TypeAnnotations(false), 0, "inference false stays explicit")
	local inferred = plain:TypeAnnotations(true)
	suite:check(#inferred > 0, "inference true adds records")
	suite:check(plain:TypeAnnotations(true) == inferred, "inferred annotations cached")
	suite:eq(#plain:TypeAnnotations(), 0, "explicit cache stays separate from inferred")
	local K = E.TypeAnnotationKinds
	local byName = {}
	for _, item in ipairs(inferred) do
		suite:eq(item.inferred, true, "inferred flag true")
		suite:eq(plain:Unparse(item.type_), item.text, "inferred type node unparses to text")
		if item.name then
			byName[item.name] = item
		end
	end
	suite:eq(byName.x.kind, K.Local, "inferred local kind")
	suite:eq(byName.x.text, "number", "inferred local type")
	suite:eq(byName.x.variable, plain.variables[1], "inferred local variable link")

	local src = [[
type Entity = { id: number, name: string }
local function add(a, b)
	return a + b
end
local sum = add(1, 2)
local t = { x = 1, y = "two", 3 }
local field = t.x
local function id(value)
	return value
end
local n = id(5)
for i = 1, 3 do
	print(i)
end
for k, v in pairs({ alpha = 1, beta = 2 }) do
	print(k, v)
end
local c = if sum > 0 then "yes" else "no"
local s = `value {n}`
local r = math.max(n, 3)
local q = string.rep("a", 2)
const typed: number = 1
const untyped = typed + 1
const function double(value)
	return value * 2
end
]]
	local d = Doc.new(src)
	suite:check(d.ok, "inference source parses")
	local all = d:TypeAnnotations(true)
	local vars = {}
	local constants = {}
	local expressions = 0
	for _, item in ipairs(all) do
		if item.inferred then
			if item.kind == K.Expression then
				expressions += 1
			elseif item.kind == K.Const then
				constants[item.name] = item
			end
			if item.variable then
				vars[item.name] = item
			end
		end
	end
	suite:eq(vars.a.kind, K.Parameter, "inferred parameter kind")
	suite:eq(vars.a.text, "number", "inferred parameter type from binary op")
	suite:eq(vars.sum.text, "number", "inferred call result type")
	suite:eq(vars.t.text, "{number, x: number, y: string}", "inferred table type")
	suite:eq(vars.field.text, "number", "inferred field access type")
	suite:eq(vars.value.text, "number", "call-site parameter inference")
	suite:eq(vars.n.text, "number", "inferred call through function")
	suite:eq(vars.i.text, "number", "inferred numeric for variable")
	suite:eq(vars.k.text, "string", "inferred pairs key")
	suite:eq(vars.v.text, "number", "inferred pairs value")
	suite:eq(vars.c.text, "string", "inferred if expression branch join")
	suite:eq(vars.s.text, "string", "inferred interpolated string")
	suite:eq(vars.r.text, "number", "inferred math call result")
	suite:eq(vars.q.text, "string", "inferred string library call result")
	suite:eq(vars.add.text, "(a: number, b: number) -> number", "inferred function type includes return")
	suite:eq(vars.id.text, "(value: number) -> number", "inferred generic function type")
	suite:eq(constants.double.text, "(value: number) -> number", "inferred const function type includes return")
	suite:eq(constants.typed, nil, "explicit const has no inferred variable record")
	suite:eq(constants.untyped.text, "number", "inferred const type")
	suite:eq(constants.untyped.inferred, true, "const inferred flag")
	suite:check(expressions > 0, "inferred expression records emitted")
	local explicit = d:TypeAnnotations()
	suite:eq(#explicit, 2, "explicit alias and const annotations extracted")
	suite:eq(explicit[1].kind, K.TypeAlias, "explicit alias kind")
	suite:eq(explicit[2].kind, K.Const, "explicit const kind")
	suite:eq(explicit[2].name, "typed", "explicit const name")
	suite:eq(explicit[2].inferred, false, "explicit inferred flag false")
end

-- Globals
local globals = doc:Globals()
suite:eq(#globals, 1, "one global")
suite:eq(globals[1].name, "print", "global print")
suite:eq(globals[1].reads, 2, "global read count")

-- Functions
local fns = doc:Functions()
suite:eq(#fns, 1, "function count")
suite:eq(fns[1].displayName, "add", "function display name")
suite:eq(#fns[1].parameters, 2, "function params")

-- Unused variables
local unused = doc:UnusedVariables()
local unusedNames = {}
for _, issue in ipairs(unused) do
	unusedNames[issue.name] = issue
end
suite:check(unusedNames.unused ~= nil, "unused local detected")
suite:eq(unusedNames.unused.kind, E.Issues.UnusedVariable, "unused kind")
suite:eq(unusedNames.unused.reason, E.Reasons.NeverRead, "unused reason")
suite:check(unusedNames.a == nil, "used param not reported")
suite:check(unusedNames.b == nil, "used param not reported")
suite:eq(#unused, 1, "only one unused issue")

-- Audit includes shadowing
local audit = doc:Audit()
local kinds = {}
for _, issue in ipairs(audit) do
	kinds[issue.kind] = (kinds[issue.kind] or 0) + 1
end
suite:eq(kinds[E.Issues.UnusedVariable] or 0, 1, "audit unused")
suite:eq(kinds[E.Issues.ShadowedName] or 0, 1, "audit shadowed")

-- Rename variable
local inner = locals[4].variables[1]
local edits = doc:RenameVariable(inner, "innerX")
suite:eq(#edits, 2, "rename variable edits")
local newSource = doc:Apply(edits)
suite:check(string.find(newSource, "local innerX = 5", 1, true) ~= nil, "rename declaration applied")
suite:check(string.find(newSource, "print(innerX)", 1, true) ~= nil, "rename reference applied")
suite:check(string.find(newSource, "local x = 1", 1, true) ~= nil, "outer x untouched")

-- Rename global
local gedits = doc:RenameGlobal("print", "log")
suite:eq(#gedits, 2, "rename global edits")
local renamed = doc:Apply(gedits)
suite:check(string.find(renamed, "log(add(x, 3))", 1, true) ~= nil, "global rename applied")

-- Unparse round trip
local unparsed = doc:Unparse()
local doc2 = Doc.new(unparsed)
suite:check(doc2.ok, "unparsed code reparses")
suite:eq(doc2:Unparse(), unparsed, "unparse is stable")
suite:check(doc2:Unparse() == unparsed, "unparse stable equality")

-- Search/Replace edits
do
	local d = Doc.new("local a = 1\nreturn a")
	local ret = d.root.statements[2].values[1]
	local new = d:Apply({ d:Replace(ret, "a + 1") })
	suite:eq(new, "local a = 1\nreturn a + 1", "replace edit")
	local inserted = d:Apply({ d:InsertBefore(d.root.statements[1], "-- hi\n") })
	suite:eq(inserted, "-- hi\nlocal a = 1\nreturn a", "insert before edit")
	local after = d:Apply({ d:InsertAfter(d.root.statements[1], "\n-- end") })
	suite:eq(after, "local a = 1\n-- end\nreturn a", "insert after edit")
	local removed = d:Apply({ d:Remove(d.root.statements[2]) })
	suite:eq(removed, "local a = 1\n", "remove edit")
	local bad, err = d:Apply({ d:Replace(ret, "x"), d:Replace(ret, "y") })
	suite:eq(bad, nil, "overlapping edits rejected")
	suite:check(err ~= nil, "overlap error message")
end

-- Complexity
do
	local d = Doc.new([[
local function f(n)
	local s = 0
	for i = 1, n do
		if i % 2 == 0 then
			s += i
		end
	end
	return s
end
]])
	local c = d:Complexity()
	suite:eq(c.functions, 1, "complexity functions")
	suite:eq(c.loops, 1, "complexity loops")
	suite:eq(c.branches, 2, "complexity branches")
	suite:eq(c.maxNesting, 3, "complexity nesting")
	suite:eq(c.statements, 6, "complexity statements")
end

-- Shadowing and Unreachable ---------------------------------------------------
do
	local d = Doc.new("local x = 1\ndo\n\tlocal x = 2\n\tprint(x)\nend\nreturn x")
	local shadow = d:Shadowing()
	suite:eq(#shadow, 1, "shadowing count")
	suite:eq(shadow[1].name, "x", "shadowing name")
	suite:eq(shadow[1].kind, E.Issues.ShadowedName, "shadowing kind")
	suite:check(d:Shadowing() == shadow, "shadowing cached")
	suite:eq(#d:Unreachable(), 0, "no unreachable")

	local u = Doc.new("local function f()\n\treturn 1\n\tprint(2)\nend\nreturn f")
	local unreachable = u:Unreachable()
	suite:eq(#unreachable, 1, "unreachable count")
	suite:eq(unreachable[1].kind, E.Issues.UnreachableCode, "unreachable kind")
	suite:eq(unreachable[1].node.kind, E.Statements.ExprStatement, "unreachable node")
	suite:check(u:Unreachable() == unreachable, "unreachable cached")
end

-- Edits.format and Doc:FormatEdit ----------------------------------------------
do
	local Edits = Harness.loadFile("Doc/Edits")
	local d = Doc.new("local x = 1\nreturn x")
	local one = d:Find(E.Expressions.Number)[1]
	local edit = d:Replace(one, "42")
	suite:eq(Edits.format(edit, d.source), "- 1\n+ 42", "edit format replace")
	suite:eq(d:FormatEdit(edit), "- 1\n+ 42", "doc format edit")
	suite:eq(d:FormatEdit(d:Remove(d.root.statements[1]), 20), "- local x = 1\n+ ", "edit format remove")
	suite:eq(d:FormatEdit(d:InsertBefore(one, "0 + ")), "- \n+ 0 + ", "edit format insert")
	local longDoc = Doc.new("return 'abcdefghij'")
	local strNode = longDoc:Find(E.Expressions.String)[1]
	suite:eq(longDoc:FormatEdit(longDoc:Replace(strNode, "'xyz'"), 4), "- 'abc...\n+ 'xyz...", "edit format respects maxLength")
end

assert(suite:report())
