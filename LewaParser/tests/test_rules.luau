local Harness = require("./harness")
local LewaParser = Harness.LoadMain()
local E = LewaParser.Enums
local Rules = LewaParser.Rules
local T = Harness.loadFile("Lexer/TokenKinds")
local Factory = Harness.loadFile("Parser/Factory")
local Cursor = Harness.loadFile("Parser/Cursor")

local suite = Harness.suite("rules")
local P = LewaParser.Parse

-- Validation and normalization -------------------------------------------------
do
	suite:throws(function()
		Rules.define({})
	end, "rule needs id")
	suite:throws(function()
		Rules.define({ id = "x" })
	end, "rule needs check")
	suite:throws(function()
		Rules.pack({})
	end, "pack needs id")
	suite:throws(function()
		Rules.pack({ id = "p", syntax = { { id = "s" } } })
	end, "feature needs a parse hook")
	suite:eq(type(Rules.builtin), "table", "builtin packs exposed")
	suite:check(Rules.packs.ConditionalBindings ~= nil, "named builtin pack exposed")
	suite:eq(Rules.resolve(nil).syntax[1].id, "luau.conditional-bindings.syntax", "builtin syntax resolved")
end

-- Basic rule, issues, and fixes ------------------------------------------------
do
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
				}
			end
			return nil
		end,
		fix = function(ctx, issue)
			return ctx:Replace(issue.node, "log")
		end,
	})
	local doc = P("print(1)\nprint(2)", { rules = { callRule } })
	local issues = doc:RunRules()
	suite:eq(#issues, 2, "rule found two calls")
	suite:eq(issues[1].ruleId, "demo.no-print", "rule id attached")
	suite:eq(issues[1].title, "Avoid print", "rule title attached")
	suite:eq(issues[1].kind, "demo.NoPrint", "custom kind kept")
	suite:eq(issues[1].message, "avoid print", "message kept")
	suite:eq(issues[1].severity, E.Severity.Warning, "severity kept")
	suite:eq(issues[1].confidence, E.Confidence.Exact, "confidence kept")
	suite:eq(issues[1].location.begin.line, 0, "location attached")
	suite:eq(issues[1].text, "print(1)", "context text helper")
	suite:eq(issues[1].parentKind, E.Statements.ExprStatement, "context parent helper")
	suite:eq(issues[1].data.args, 1, "issue data kept")
	suite:check(doc:RunRules() == issues, "default rule run is cached")
	suite:eq(#doc:RunRules({ builtin = false }), 0, "option override disables configured rules")

	local edits = Rules.edits(doc, issues)
	suite:eq(#edits, 2, "edits collected")
	local fixed = doc:FixRules()
	suite:eq(fixed, "log(1)\nlog(2)", "fix applied")
	suite:check(P(fixed).ok, "fixed source parses")
	suite:eq(Rules.fix(doc, issues), fixed, "explicit issues fix matches")
end

-- Multiple issues from one node, wildcard and predicate rules ------------------
do
	local listRule = Rules.define({
		id = "demo.local-names",
		appliesTo = E.Statements.Local,
		check = function(_ctx, node)
			local out = {}
			for i, name in ipairs(node.names) do
				out[i] = {
					kind = "demo.LocalName",
					message = "local " .. name,
					name = name,
				}
			end
			return out
		end,
	})
	local doc = P("local a, b = 1, 2\nlocal c = 3")
	local issues = doc:RunRules({ rules = { listRule } })
	suite:eq(#issues, 3, "list of issues returned")
	suite:eq(issues[1].name, "a", "first name issue")
	suite:eq(issues[2].name, "b", "second name issue")
	suite:eq(issues[3].name, "c", "third name issue")
	suite:eq(issues[1].node.kind, E.Statements.Local, "node defaults to visited node")

	local visited = 0
	local wildcardRule = Rules.define({
		id = "demo.count",
		check = function(_ctx, _node)
			visited += 1
			return nil
		end,
	})
	doc:RunRules({ builtin = false, rules = { wildcardRule } })
	suite:check(visited > 5, "wildcard rule visits every node")

	local numberRule = Rules.define({
		id = "demo.big-number",
		appliesTo = Rules.pattern({
			kind = E.Expressions.Number,
			where = function(node)
				return node.value > 10
			end,
		}),
		check = function(_ctx, _node)
			return { message = "big number" }
		end,
	})
	local bigIssues = P("local x = 1 + 20 + 300"):RunRules({ builtin = false, rules = { numberRule } })
	suite:eq(#bigIssues, 2, "predicate rule matched two numbers")

	local pairRule = Rules.define({
		id = "demo.pair",
		appliesTo = { E.Expressions.Number, E.Expressions.String },
		check = function(_ctx, _node)
			return { message = "literal" }
		end,
	})
	local pairIssues = P("local x = 1 + 'a'"):RunRules({ builtin = false, rules = { pairRule } })
	suite:eq(#pairIssues, 2, "array appliesTo matched both kinds")
end

-- Pattern helpers ----------------------------------------------------------------
do
	local doc = P("local x = 5 + 'a'\nlocal y = x.field")
	local numbers = doc:Find(E.Expressions.Number)
	local number = numbers[1]
	local stringNode = doc:Find(E.Expressions.String)[1]
	local fieldNode = doc:Find(E.Expressions.Field)[1]
	local Pattern = Rules.Pattern
	suite:check(Pattern.compile(E.Expressions.Number)(number), "kind pattern")
	suite:eq(Pattern.compile(E.Expressions.Number)(stringNode), false, "kind pattern rejects")
	suite:check(Pattern.compile({ kind = { E.Expressions.Number, E.Expressions.String } })(stringNode), "kind list pattern")
	suite:check(Pattern.compile({ kind = E.Expressions.Number, where = function(n) return n.value == 5 end })(number), "where pattern")
	suite:eq(Pattern.compile({ kind = E.Expressions.Number, where = function(n) return n.value == 6 end })(number), false, "where pattern rejects")
	suite:check(Pattern.any(E.Expressions.Number, E.Expressions.Bool)(number), "any pattern")
	suite:check(Pattern.all(E.Expressions.Number, function(n) return n.value == 5 end)(number), "all pattern")
	suite:check(Pattern.field("object", E.Expressions.Local)(fieldNode), "field pattern")
	suite:check(Pattern.negate(E.Expressions.Number)(stringNode), "negate pattern")
	suite:eq(Pattern.compile({ E.Expressions.Number, E.Expressions.String })(stringNode), true, "array pattern")
end

-- Custom syntax feature: prefix expression `?x` -> `#x` ------------------------
do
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
	suite:eq(P("local x = ?t").ok, false, "custom prefix off by default")

	local pack = Rules.pack({
		id = "demo.syntax-pack",
		title = "Demo syntax pack",
		syntax = { questionFeature },
	})
	local doc = P("local x = ?t\nif ?flag then print(x) end", { packs = { pack } })
	suite:check(doc.ok, "custom prefix parses with pack")
	local first = doc.root.statements[1].values[1]
	suite:eq(first.kind, E.Expressions.Unary, "custom node produced")
	suite:eq(first.op, E.UnaryOps.Length, "custom node op")
	local ifNode = doc.root.statements[2]
	suite:eq(ifNode.condition.kind, E.Expressions.Unary, "custom prefix in condition")
	suite:eq(doc:Unparse(), "local x = #t\nif #flag then\n    print(x)\nend", "custom prefix unparse")
end

-- Custom syntax feature: statement `unless cond then ... end` ------------------
do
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
	suite:eq(P("unless x then print(1) end").ok, false, "custom statement off by default")

	local parser = LewaParser.new({
		syntax = { unlessFeature },
		packs = {
			Rules.pack({
				id = "demo.unless-pack",
				syntax = { unlessFeature },
			}),
		},
	})
	local doc = parser:Parse([[
unless ready then
	if local item = queue:pop() then
		print(item)
	end
end
]])
	suite:check(doc.ok, "custom statement composes with conditional bindings")
	local ifNode = doc.root.statements[1]
	suite:eq(ifNode.kind, E.Statements.If, "unless becomes if")
	suite:eq(ifNode.condition.kind, E.Expressions.Unary, "unless negates condition")
	suite:eq(ifNode.condition.op, E.UnaryOps.Not, "unless uses not")
	suite:eq(ifNode.thenBlock.statements[1].kind, E.Statements.If, "nested conditional binding parsed")
	suite:eq(type(doc:RunRules()), "table", "rules still run on custom syntax")
	local reparse = P(doc:Unparse())
	suite:check(reparse.ok, "unparsed unless output parses")
	suite:eq(reparse.root.statements[1].condition.kind, E.Expressions.Unary, "unparse normalized unless to not")
end

-- Syntax feature override by id -------------------------------------------------
do
	local override = Rules.pack({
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
	local doc = P("if local x = 1 then print(x) end", { packs = { override } })
	suite:eq(doc.ok, false, "feature with same id overrides builtin")
end

-- Static issue edits and context helpers ----------------------------------------
do
	local staticRule = Rules.define({
		id = "demo.static-fix",
		appliesTo = E.Expressions.Number,
		check = function(ctx, node)
			if node.value == 1 then
				return {
					message = "replace one",
					edits = { ctx:Replace(node, "42") },
				}
			end
			return nil
		end,
	})
	local doc = P("local x = 1 + 2")
	local issues = doc:RunRules({ rules = { staticRule } })
	suite:eq(#issues, 1, "static fix issue")
	suite:eq(doc:FixRules(issues), "local x = 42 + 2", "issue edits applied")
	suite:eq(Rules.fix(doc, issues), "local x = 42 + 2", "Rules.fix uses issue edits")
end

-- Rule options by id ----------------------------------------------------------
do
	local constDoc = P("if const x = 1 then x = 2 end")
	suite:eq(#constDoc:RunRules(), 1, "builtin const rule on by default")
	suite:eq(#constDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = false } }), 0, "rule option false disables rule")
	suite:eq(#constDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = "off" } }), 0, "rule option off disables rule")
	suite:check(P("if local x = 1 then print(x) end", { rules = { ["luau.conditional-bindings.const-assignment"] = false } }).ok, "disabling a rule keeps syntax")
	suite:eq(constDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = "error" } })[1].severity, E.Severity.Error, "rule option error sets severity")
	suite:eq(constDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = "warn" } })[1].severity, E.Severity.Warning, "rule option warn sets severity")
	suite:eq(constDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = "info" } })[1].severity, E.Severity.Info, "rule option info sets severity")
	suite:eq(#constDoc:RunRules({ rules = { ["luau.conditional-bindings.const-assignment"] = true } }), 1, "rule option true keeps rule")

	local mixRule = Rules.define({
		id = "demo.config-mix",
		appliesTo = E.Expressions.Number,
		check = function()
			return { message = "num" }
		end,
	})
	local mixed = P("local x = 1", { rules = { mixRule, ["demo.config-mix"] = "error" } }):RunRules()
	suite:eq(#mixed, 1, "array rule with config runs")
	suite:eq(mixed[1].severity, E.Severity.Error, "mixed config overrides severity")
	suite:throws(function()
		P("local x = 1"):RunRules({ rules = { ["demo.config-mix"] = "loud" } })
	end, "bad rule option throws")
end

-- Fix passes ------------------------------------------------------------------
do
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
	local doc = P("local x = 1", { builtin = false, rules = { bumpRule } })
	suite:eq(doc:FixRules(), "local x = 2", "single pass fix by default")
	suite:eq(doc:FixRules(nil, { builtin = false, rules = { bumpRule }, passes = 2 }), "local x = 3", "two fix passes")
	suite:eq(doc:FixRules(nil, { builtin = false, rules = { bumpRule }, passes = 10 }), "local x = 3", "fix passes stop when stable")
	local firstPass = doc:RunRules()
	suite:eq(Rules.fix(doc, firstPass, { builtin = false, rules = { bumpRule }, passes = 2 }), "local x = 3", "explicit issues fix then rerun")
end

-- Context helpers -------------------------------------------------------------
do
	local helperRule = Rules.define({
		id = "demo.ctx-helpers",
		appliesTo = E.Statements.Local,
		check = function(ctx, node)
			local children = ctx:Children(node)
			return {
				message = "local",
				inFunction = ctx:IsInside(node, E.Expressions.Function),
				ownKind = ctx:IsInside(node, E.Statements.Local),
				childCount = #children,
				firstChildKind = children[1] and children[1].kind,
			}
		end,
	})
	local doc = P("local x = 1\nlocal function f()\n\tlocal y = 2\nend")
	local issues = doc:RunRules({ builtin = false, rules = { helperRule } })
	suite:eq(#issues, 2, "ctx helper issues")
	suite:eq(issues[1].inFunction, false, "IsInside false outside function")
	suite:eq(issues[2].inFunction, true, "IsInside true inside function")
	suite:eq(issues[1].ownKind, true, "IsInside counts the node itself")
	suite:eq(issues[1].childCount, 1, "Children count")
	suite:eq(issues[1].firstChildKind, E.Expressions.Number, "Children first kind")
end

-- Exported const and function reassignment
do
	local doc = P("export const MAX = 10\nexport function f() end\nMAX = 1\nf = 1\nexport local count = 0\ncount = 1")
	suite:check(doc.ok, "export const/function parse for rules")
	local constIssues = {}
	for _, issue in ipairs(doc:RunRules()) do
		if issue.kind == E.Issues.ConstAssignment then
			constIssues[#constIssues + 1] = issue
		end
	end
	suite:eq(#constIssues, 2, "export const and function reassignment issues")
	suite:eq(constIssues[1].name, "MAX", "export const reassignment name")
	suite:eq(constIssues[2].name, "f", "export function reassignment name")
	local exportedDoc = P("export local unusedExport = 1\nexport function unusedFn() end")
	suite:eq(#exportedDoc:UnusedVariables(), 0, "exported bindings are not unused")
	local functionConst = P("export const x = 1\nfunction x() end")
	local fnIssues = {}
	for _, issue in ipairs(functionConst:RunRules()) do
		if issue.kind == E.Issues.ConstAssignment then
			fnIssues[#fnIssues + 1] = issue
		end
	end
	suite:eq(#fnIssues, 1, "function declaration reassigning const is reported")
	suite:eq(fnIssues[1].name, "x", "function declaration const name")
	local renameDoc = P("export local f\nfunction f() return 1 end\nreturn f")
	local renamed = renameDoc:Apply(renameDoc:RenameVariable(renameDoc.root.statements[1].variables[1], "g"))
	suite:eq(renamed, "export local g\nfunction g() return 1 end\nreturn g", "rename exported local and function declaration")
end

assert(suite:report())
