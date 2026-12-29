-- Rule backend: lint rules, syntax features, packs, and a single-walk engine.
--
-- Quick use:
--   local Rules = LewaParser.Rules
--   local rule = Rules.define({
--       id = "my.no-print",
--       appliesTo = E.Expressions.Call,
--       check = function(ctx, node) ... return issue end,
--       fix = function(ctx, issue, node) return ctx:Replace(node, "log") end,
--   })
--   local doc = LewaParser.Parse(source, { rules = { rule } })
--   local issues = doc:RunRules()
--   local fixed = doc:FixRules()
--
-- Syntax features use the same pack system:
--   local feature = {
--       id = "my.syntax",
--       parseStatement = function(p) ... end,
--       parsePrefix = function(p) ... end,
--       parseCondition = function(p, mode) ... end,
--   }
--   local pack = Rules.pack({ id = "my.pack", syntax = { feature }, rules = { rule } })
--   local doc = LewaParser.Parse(source, { packs = { pack } })
--
-- Set `builtin = false` to parse base Luau without the built-in packs.
local Types = require(script.Parent.Types)
local Registry = require(script.Registry)
local Engine = require(script.Engine)
local Context = require(script.Context)
local Pattern = require(script.Pattern)
local Packs = require(script.Packs)

--[=[
	Rule backend for lint rules, syntax features and packs. Rules run in one tree
	walk. Pass rules, packs or syntax features in parse options to activate them.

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

	local doc = LewaParser.Parse("print(1)", { rules = { noPrint } })
	print(#doc:RunRules()) -- 1
	```

	@class Rules
]=]
local Rules = {}

--[=[
	The rule context passed to `check` and `fix` functions. It exposes the
	Doc, source, options, parent lookup, node search, text helpers and edit
	constructors.

	```lua
	local E = LewaParser.Enums
	local rule = LewaParser.Rules.define({
		id = "my.print-parent",
		appliesTo = E.Expressions.Global,
		check = function(ctx, node)
			if node.name ~= "print" then
				return nil
			end
			return {
				message = string.format("inside call: %s", tostring(ctx:IsInside(node, E.Expressions.Call))),
				name = node.name,
			}
		end,
	})

	local doc = LewaParser.Parse("print(1)")
	local issues = doc:RunRules({ rules = { rule } })
	print(issues[1].message) -- inside call: true
	```
	@prop Context Types.ContextModule
	@within Rules
	@readonly
]=]

--[=[
	Pattern helpers: `compile`, `all`, `any`, `field` and `negate`. Build a
	node predicate with `Rules.pattern(spec)` and use it as `appliesTo`.

	```lua
	local Pattern = LewaParser.Rules.Pattern
	local isNumber = LewaParser.Rules.pattern(LewaParser.Enums.Expressions.Number)
	local notNumber = Pattern.negate(isNumber)
	print(notNumber({ kind = LewaParser.Enums.Expressions.String })) -- true
	```
	@prop Pattern Types.PatternModule
	@within Rules
	@readonly
]=]

--[=[
	Built-in packs by name. The current pack is `ConditionalBindings`.

	```lua
	local pack = LewaParser.Rules.packs.ConditionalBindings
	print(pack.id) -- luau.conditional-bindings
	```
	@prop packs { [string]: Types.Pack }
	@within Rules
	@readonly
]=]

--[=[
	The list of built-in packs, in activation order.
	@prop builtin { Types.Pack }
	@within Rules
	@readonly
]=]

Rules.Context = Context :: Types.ContextModule
Rules.Pattern = Pattern
Rules.packs = Packs
Rules.builtin = Packs.builtin

local defaultResolution = Registry.resolve({}, Packs.builtin)

--[=[
	Checks and normalizes a rule record. The returned rule is frozen and can be
	passed in `options.rules` or included in a pack.

	```lua
	local E = LewaParser.Enums
	local Rules = LewaParser.Rules

	local rule = Rules.define({
		id = "my.no-print",
		title = "Avoid print",
		severity = E.Severity.Warning,
		appliesTo = E.Expressions.Call,
		check = function(ctx, node)
			local callee = node.callee
			if callee.kind == E.Expressions.Global and callee.name == "print" then
				return { message = "avoid print", node = callee }
			end
			return nil
		end,
	})

	print(rule.id) -- my.no-print
	```

	@param spec Types.RuleSpec -- Rule fields. `id` and `check` are required. `title`, `description`, `severity`, `confidence`, `appliesTo` and `fix` are optional.
	@return Types.Rule -- The normalized, frozen rule.
	@within Rules
]=]
function Rules.define(spec: Types.RuleSpec): Types.Rule
	return Registry.normalizeRule(spec)
end

--[=[
	Checks and normalizes a pack of rules and syntax features. A pack groups
	related rules under one id and can add parser syntax features.

	```lua
	local E = LewaParser.Enums
	local Rules = LewaParser.Rules

	local pack = Rules.pack({
		id = "my.pack",
		title = "My pack",
		rules = {
			{
				id = "my.no-print",
				appliesTo = E.Expressions.Call,
				check = function(ctx, node)
					local callee = node.callee
					if callee.kind == E.Expressions.Global and callee.name == "print" then
						return { message = "avoid print", node = callee }
					end
					return nil
				end,
			},
		},
	})

	local doc = LewaParser.Parse("print(1)", { packs = { pack } })
	print(#doc:RunRules()) -- 1
	```

	@param spec Types.PackSpec -- Pack fields. `id` is required. `title`, `description`, `rules` and `syntax` are optional.
	@return Types.Pack -- The normalized, frozen pack.
	@within Rules
]=]
function Rules.pack(spec: Types.PackSpec): Types.Pack
	return Registry.normalizePack(spec)
end

--[=[
	Builds a reusable node predicate from a node kind, an array of kinds, a
	predicate function, or a pattern table `{ kind?, where? }`. The result can
	be used as `appliesTo` or called directly on a node.

	```lua
	local E = LewaParser.Enums
	local Rules = LewaParser.Rules

	local isPrintCall = Rules.pattern({
		kind = E.Expressions.Call,
		where = function(node)
			local callee = node.callee
			return callee.kind == E.Expressions.Global and callee.name == "print"
		end,
	})

	local doc = LewaParser.Parse([[
		print(1)
		log(2)
	]])
	local calls = doc:Find(E.Expressions.Call)
	print(isPrintCall(calls[1])) -- true
	print(isPrintCall(calls[2])) -- false
	```

	@param spec Types.PatternSpec -- Kind symbol, array of pattern specs, predicate function, or table with `kind` and `where`.
	@return Types.PatternPredicate -- A function `(node) -> boolean`.
	@within Rules
]=]
function Rules.pattern(spec: Types.PatternSpec): Types.PatternPredicate
	return Pattern.compile(spec)
end

--[=[
	Resolves built-in packs and the option packs, rules and syntax into active
	sets. Use it to inspect which packs, rules and syntax features an options
	table enables.

	```lua
	local resolution = LewaParser.Rules.resolve({ builtin = false })
	print(#resolution.packs, #resolution.rules) -- 0 0
	```

	@param options Types.Options? -- Parse options. `nil` resolves the default built-ins.
	@return Types.Resolution -- Active sets `{ packs, rules, syntax }`.
	@within Rules
]=]
function Rules.resolve(options: Types.Options?): Types.Resolution
	if options == nil
		or (options.builtin == nil
			and options.packs == nil
			and options.rules == nil
			and options.syntax == nil)
	then
		return defaultResolution
	end
	return Registry.resolve(options, Packs.builtin)
end

--[=[
	Returns the active syntax features for parser options. The parser calls this
	to enable syntax hooks from option packs.

	```lua
	local syntax = LewaParser.Rules.syntaxFor({ builtin = false })
	print(#syntax) -- 0
	```

	@param options Types.Options? -- Parse options, or `nil` for defaults.
	@return { Types.SyntaxFeature } -- Active syntax features.
	@within Rules
]=]
function Rules.syntaxFor(options: Types.Options?): { Types.SyntaxFeature }
	if options == nil
		or (options.builtin == nil
			and options.packs == nil
			and options.rules == nil
			and options.syntax == nil)
	then
		return defaultResolution.syntax
	end
	return Registry.resolve(options, Packs.builtin).syntax
end

--[=[
	Runs all active rules on a document in one tree walk. Use `doc:RunRules` to
	use the document options and caching.

	```lua
	local E = LewaParser.Enums
	local Rules = LewaParser.Rules

	local rule = Rules.define({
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

	local doc = LewaParser.Parse("print(1)")
	local issues = Rules.run(doc, { rules = { rule } })
	print(#issues, issues[1].ruleId) -- 1 my.no-print
	```

	@param doc Types.DocLike -- Document to check.
	@param options Types.Options? -- Parse options, or the document options when `nil`.
	@return { Types.Issue } -- Issues found by the active rules.
	@within Rules
]=]
function Rules.run(doc: Types.DocLike, options: Types.Options?): { Types.Issue }
	local resolved = Rules.resolve(options or doc.options)
	return Engine.run(doc, resolved, options or doc.options)
end

--[=[
	Returns the edits that fix the given issues, or all active rule issues when
	`issues` is `nil`. It does not apply the edits.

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

	local doc = LewaParser.Parse("print(1)", { rules = { noPrint } })
	local edits = Rules.edits(doc)
	print(#edits, edits[1].text) -- 1 log
	```

	@param doc Types.DocLike -- Document that owns the issues.
	@param issues { Types.Issue }? -- Issues to fix, or `nil` to run the active rules first.
	@param options Types.Options? -- Parse options used when issues are not passed.
	@return { Types.Edit } -- Edits produced by the fixes. The list can be empty.
	@within Rules
]=]
function Rules.edits(doc: Types.DocLike, issues: { Types.Issue }?, options: Types.Options?): { Types.Edit }
	local resolved = Rules.resolve(options or doc.options)
	local list = issues or Engine.run(doc, resolved, options or doc.options)
	return Engine.edits(doc, list, resolved, options or doc.options)
end

--[=[
	Applies rule fixes with `doc:Apply` and returns the new source text. When a
	fix fails or the edits overlap, it returns `nil` and the error message.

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

	local doc = LewaParser.Parse("print(1)", { rules = { noPrint } })
	local source, err = Rules.fix(doc)
	print(source, err) -- log(1) nil
	```

	@param doc Types.DocLike -- Document that owns the issues.
	@param issues { Types.Issue }? -- Issues to fix, or `nil` to run the active rules first.
	@param options Types.Options? -- Parse options used when issues are not passed.
	@return string? -- The fixed source text, or `nil` when a fix failed.
	@return string? -- The error message, or `nil` on success.
	@within Rules
]=]
function Rules.fix(doc: Types.DocLike, issues: { Types.Issue }?, options: Types.Options?): (string?, string?)
	local resolved = Rules.resolve(options or doc.options)
	local list = issues or Engine.run(doc, resolved, options or doc.options)
	return Engine.fix(doc, list, resolved, options or doc.options)
end

return table.freeze(Rules)
