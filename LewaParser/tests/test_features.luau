local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local E = LewaParser.Enums

local suite = Harness.suite("features")
local P = LewaParser.Parse

local function hasError(doc, needle)
	for _, err in ipairs(doc.errors) do
		if string.find(err.message, needle, 1, true) then
			return true
		end
	end
	return false
end

-- Recursion limit -------------------------------------------------------------
do
	local deep = "local x = " .. string.rep("(", 120) .. "1" .. string.rep(")", 120)
	local doc = P(deep, { recursionLimit = 30 })
	suite:check(not doc.ok, "recursion limit makes doc not ok")
	suite:check(hasError(doc, "recursion limit"), "recursion limit error message")
	suite:check(P("local x = (((1)))").ok, "normal nesting parses")
	local after = P(deep .. "\nlocal good = 1", { recursionLimit = 30 })
	local hasGood = false
	for _, stmt in ipairs(after.root.statements) do
		if stmt.kind == E.Statements.Local and stmt.names and stmt.names[1] == "good" then
			hasGood = true
		end
	end
	suite:check(hasGood, "parser continues after recursion limit")
end

-- Error limit -----------------------------------------------------------------
do
	local lines = {}
	for i = 1, 20 do
		lines[i] = "local a" .. i .. " = = 1"
	end
	local doc = P(table.concat(lines, "\n"), { errorLimit = 3 })
	suite:eq(#doc.errors, 3, "error limit caps errors")
	suite:check(not doc.ok, "error limit doc not ok")
	local docNoLimit = P(table.concat(lines, "\n"), { noErrorLimit = true })
	suite:eq(#docNoLimit.errors, 20, "noErrorLimit keeps all errors")
end

-- Type length limit -----------------------------------------------------------
do
	local src = "type T = " .. string.rep("number | ", 30) .. "number"
	local doc = P(src, { typeLengthLimit = 10 })
	suite:check(not doc.ok, "type length limit makes doc not ok")
	suite:check(hasError(doc, "type length limit"), "type length limit error message")
	suite:check(P(src).ok, "normal type length parses")
	local separate = string.rep("type T = number\n", 20)
	suite:check(P(separate, { typeLengthLimit = 5 }).ok, "type length resets per statement")
end

-- CST data --------------------------------------------------------------------
do
	local src = "local a, b = f(1, 2), { x = 3, [k] = 4 }\nreturn a + b"
	local doc = P(src, { storeCstData = true })
	suite:check(doc.ok, "cst doc parses")
	local localStmt = doc.root.statements[1]
	suite:check(localStmt.cst ~= nil, "local has cst")
	suite:eq(localStmt.cst.equalsPosition.line, 0, "cst equals line")
	suite:eq(localStmt.cst.equalsPosition.column, 11, "cst equals column")
	suite:eq(#localStmt.cst.commaPositions, 2, "cst comma positions")
	suite:eq(localStmt.cst.colonPositions ~= nil, true, "cst colon positions list")
	local call = doc:Find(E.Expressions.Call)[1]
	suite:check(call.cst.openPosition ~= nil and call.cst.closePosition ~= nil, "call paren positions")
	suite:eq(call.cst.closePosition.column, 19, "call close paren column")
	suite:eq(#call.cst.commaPositions, 1, "call comma positions")
	local tbl = doc:Find(E.Expressions.Table)[1]
	suite:check(tbl.cst.openPosition ~= nil and tbl.cst.closePosition ~= nil, "table brace positions")
	suite:check(tbl.items[1].cst.equalsPosition ~= nil, "table item equals position")
	suite:check(tbl.items[2].cst.openPosition ~= nil, "table key open bracket position")
	suite:eq(tbl.items[1].cst.separator, ",", "table item separator")
	local binary = doc:Find(E.Expressions.Binary)[1]
	suite:eq(binary.cst.opPosition.line, 1, "binary op line")
	suite:eq(binary.cst.opPosition.column, 9, "binary op column")

	local docNoCst = P(src)
	suite:eq(docNoCst:Find(E.Expressions.Call)[1].cst, nil, "no cst by default")

	local typedLoops = P("for i: number = 1, 3 do end\nfor k: string, v: number in pairs(t) do end", { storeCstData = true })
	suite:check(typedLoops.ok, "cst typed loops parse")
	local numericFor = typedLoops.root.statements[1]
	suite:eq(#numericFor.cst.colonPositions, 1, "numeric typed for colon position count")
	suite:eq(numericFor.cst.colonPositions[1].line, 0, "numeric typed for colon line")
	local genericFor = typedLoops.root.statements[2]
	suite:eq(#genericFor.cst.colonPositions, 2, "generic typed for colon position count")
	suite:eq(genericFor.cst.colonPositions[2].line, 1, "generic typed for second colon line")

	local strings = P([===[return 'hi', "yo", [==[raw]==]]===], { storeCstData = true })
	suite:check(strings.ok, "string doc parses")
	local found = strings:Find(E.Expressions.String)
	suite:eq(found[1].quoteStyle, "single", "single quote style")
	suite:eq(found[1].cst.sourceString, "'hi'", "string source string")
	suite:eq(found[2].quoteStyle, "double", "double quote style")
	suite:eq(found[3].quoteStyle, "long", "long quote style")
	suite:eq(found[3].cst.blockDepth, 2, "long string block depth")
end

-- Fragment parsing ------------------------------------------------------------
do
	local doc = P("return x + y", {
		parseFragment = {
			resumePosition = { line = 10, column = 4 },
			localStack = { "x", "y" },
		},
	})
	suite:check(doc.ok, "fragment parses")
	local ret = doc.root.statements[1]
	suite:eq(ret.kind, E.Statements.Return, "fragment return kind")
	local x = ret.values[1].left
	suite:eq(x.kind, E.Expressions.Local, "fragment local resolves")
	suite:eq(x.name, "x", "fragment local name")
	suite:eq(ret.location.begin.line, 10, "fragment start line")
	suite:eq(ret.location.begin.column, 4, "fragment start column")
	suite:eq(x.location.begin.column, 11, "fragment local column")
	suite:eq(doc.variables[1].reads, 1, "fragment local read count")
	suite:check(doc.variables[1].implicit, "fragment locals are implicit")
end

-- captureComments -------------------------------------------------------------
do
	local doc = P("--!strict\nlocal x = 1 -- tail", { captureComments = false })
	suite:eq(#doc.comments, 0, "captureComments false gives no comments")
	suite:eq(#doc.hotcomments, 0, "captureComments false gives no hotcomments")
	suite:check(doc.ok, "captureComments false still parses")

	local doc2 = P("-- head\n--!strict\nlocal x = 1\n--!native\n")
	suite:check(doc2.hotcomments[1].header == true, "header hotcomment true")
	suite:check(doc2.hotcomments[2].header == false, "late hotcomment header false")
end

-- allowDeclarationSyntax ------------------------------------------------------
do
	local src = "declare math: { abs: (number) -> number }\ndeclare function abs(n: number): number"
	local doc = P(src, { allowDeclarationSyntax = true })
	suite:check(doc.ok, "declare doc parses")
	suite:eq(#doc.root.statements, 2, "declare statement count")
	suite:eq(doc.root.statements[1].kind, E.Statements.Declare, "declare global kind")
	suite:eq(doc.root.statements[1].name, "math", "declare global name")
	suite:eq(doc.root.statements[2].isFunction, true, "declare function flag")
	suite:eq(doc.root.statements[2].name, "abs", "declare function name")
	local out = doc:Unparse()
	suite:check(string.find(out, "declare function abs(n: number): number", 1, true) ~= nil, "declare unparse function")
	local again = P(out, { allowDeclarationSyntax = true })
	suite:check(again.ok, "declare unparse reparses")
	suite:eq(again:Unparse(), out, "declare unparse stable")
end

-- Rich error nodes ------------------------------------------------------------
do
	local doc = P("local a = = 2\nlocal b = 3")
	local err = doc.root.statements[1]
	suite:eq(err.kind, E.Statements.Error, "statement error kind")
	suite:check(err.statements ~= nil and #err.statements == 1, "statement error keeps partial node")
	suite:eq(err.statements[1].kind, E.Statements.Local, "partial node is local")
	suite:eq(err.statements[1].names[1], "a", "partial node name")
	suite:eq(doc.root.statements[2].names[1], "b", "recovery still resumes next line")

	local tdoc = P("local t = { a = = 1, b = 2 }")
	suite:check(not tdoc.ok, "table error doc not ok")
	local exprErrors = tdoc:Find(E.Expressions.Error)
	suite:check(#exprErrors >= 1, "expression error node present")
	suite:check(exprErrors[1].message ~= nil, "expression error has message")
	suite:eq(exprErrors[1].kindLabel, "ExprError", "expression error label")
	local tableNode = tdoc:Find(E.Expressions.Table)[1]
	suite:check(tableNode ~= nil, "table node survives")
	suite:eq(tableNode.items[2].name, "b", "table keeps later item")
end

-- Number parse results --------------------------------------------------------
do
	local doc = P("return 1, 9007199254740993, 0xFFFFFFFFFFFFFFFFF, 0b" .. string.rep("1", 65))
	suite:check(doc.ok, "number result doc parses")
	local nums = doc:Find(E.Expressions.Number)
	suite:eq(nums[1].parseResult, "Ok", "number Ok")
	suite:eq(nums[2].parseResult, "Imprecise", "number Imprecise")
	suite:eq(nums[3].parseResult, "HexOverflow", "number HexOverflow")
	suite:eq(nums[4].parseResult, "BinOverflow", "number BinOverflow")
	local bad = P("return 1e")
	suite:check(not bad.ok, "malformed number is an error")
	suite:eq(bad:Find(E.Expressions.Number)[1].parseResult, "Malformed", "number Malformed")
end

-- Integer literals ------------------------------------------------------------
do
	suite:check(not P("return 123i").ok, "integer literal is off by default")
	local doc = P("return 123i, 0xFFFFFFFFFFFFFFFFi", { integerLiterals = true })
	suite:check(doc.ok, "integer doc parses")
	local ints = doc:Find(E.Expressions.Integer)
	suite:eq(#ints, 2, "two integer nodes")
	suite:eq(ints[1].kind, E.Expressions.Integer, "integer kind")
	suite:eq(ints[1].low, 123, "integer low")
	suite:eq(ints[1].high, 0, "integer high")
	suite:eq(ints[1].parseResult, "Ok", "integer Ok")
	suite:eq(ints[2].low, 4294967295, "max integer low")
	suite:eq(ints[2].high, 4294967295, "max integer high")
	suite:eq(ints[2].parseResult, "Ok", "max integer Ok")
	local out = doc:Unparse()
	suite:check(string.find(out, "123i", 1, true) ~= nil, "integer unparse")
	suite:check(P(out, { integerLiterals = true }).ok, "integer unparse reparses")
	local over = P("return 18446744073709551616i", { integerLiterals = true })
	suite:check(not over.ok, "integer overflow is an error")
	suite:check(hasError(over, "integer overflow"), "integer overflow message")
	suite:eq(over:Find(E.Expressions.Integer)[1].parseResult, "IntOverflow", "integer IntOverflow")
end

-- Unicode checks --------------------------------------------------------------
do
	local cyrillic = "local " .. utf8.char(0x0430) .. " = 1"
	local doc = P(cyrillic)
	suite:check(not doc.ok, "unicode identifier is an error")
	suite:check(hasError(doc, "Unicode character"), "unicode error message")
	local foundHint = false
	for _, err in ipairs(doc.errors) do
		if err.hint and string.find(err.hint, "did you mean 'a'?", 1, true) then
			foundHint = true
		end
	end
	suite:check(foundHint, "unicode confusable hint")
	local invalid = P("local " .. string.char(255) .. " = 1")
	suite:check(not invalid.ok, "invalid utf8 is an error")
	suite:check(hasError(invalid, "invalid UTF-8"), "invalid utf8 message")
end

-- Attribute checks ------------------------------------------------------------
do
	local good = P('@deprecated({ use = "read", reason = "old" })\nlocal function f() end')
	suite:check(good.ok, "good attribute parses")
	local fn = good.root.statements[1]
	suite:eq(fn.attributes[1], "deprecated", "attribute name")
	suite:eq(#fn.attributeDetails[1].args, 1, "attribute arg count")
	local out = good:Unparse()
	suite:check(string.find(out, '@deprecated({use = "read", reason = "old"})', 1, true) ~= nil, "attribute unparse with args")

	local bad = P('@deprecated({ use = 42, extra = "x" })\nlocal function f() end')
	suite:check(not bad.ok, "bad attribute is an error")
	suite:check(#bad.errors >= 2, "bad attribute records errors")
	suite:check(hasError(bad, "Only constant string"), "bad attribute value message")
	suite:check(hasError(bad, "Unknown argument 'extra'"), "bad attribute key message")

	local many = P("@deprecated(1, 2)\nlocal function f() end")
	suite:check(not many.ok, "too many attribute args is an error")
	suite:check(hasError(many, "only by 1 argument"), "too many attribute args message")
end

-- Scope depth metadata --------------------------------------------------------
do
	local src = [[
local outer = 1
local function f(a)
	for i = 1, 3 do
		local inner = outer + a + i
		return inner
	end
end
return f
]]
	local doc = P(src)
	suite:check(doc.ok, "scope metadata doc parses")
	local outer = doc.root.statements[1].variables[1]
	suite:eq(outer.functionDepth, 0, "outer function depth")
	suite:eq(outer.loopDepth, 0, "outer loop depth")
	suite:eq(outer.captured, true, "outer captured")
	local ffn = doc.root.statements[2].func
	local param = ffn.parameters[1].variable
	suite:eq(param.functionDepth, 1, "param function depth")
	suite:eq(param.loopDepth, 0, "param loop depth")
	local forNode = ffn.body.statements[1]
	suite:eq(forNode.variable.functionDepth, 1, "loop var function depth")
	suite:eq(forNode.variable.loopDepth, 1, "loop var loop depth")
	local inner = forNode.body.statements[1].variables[1]
	suite:eq(inner.functionDepth, 1, "inner function depth")
	suite:eq(inner.loopDepth, 1, "inner loop depth")
	local refs = doc:Find(E.Expressions.Local)
	local outerRef = nil
	local aRef = nil
	local iRef = nil
	for _, ref in ipairs(refs) do
		if ref.name == "outer" and ref.startIndex > outer.declaration.startIndex then
			outerRef = ref
		elseif ref.name == "a" then
			aRef = ref
		elseif ref.name == "i" then
			iRef = ref
		end
	end
	suite:check(outerRef ~= nil, "outer reference found")
	suite:eq(outerRef.upvalue, true, "outer reference is upvalue")
	suite:eq(outerRef.functionDepth, 1, "outer reference function depth")
	suite:eq(outerRef.loopDepth, 1, "outer reference loop depth")
	suite:check(aRef ~= nil, "param reference found")
	suite:eq(aRef.upvalue, false, "param reference not upvalue")
	suite:check(iRef ~= nil, "loop variable reference found")
	suite:eq(iRef.loopDepth, 1, "loop variable reference loop depth")
end

assert(suite:report())
