-- Document object: one parsed source file with tree helpers, edits, analysis,
-- and unparse methods.
local Types = require(script.Parent.Types)
local Enums = require(script.Parent.Enums)
local Parser = require(script.Parent.Parser)
local Rules = require(script.Parent.Rules)
local Unparser = require(script.Parent.Unparser)
local Walk = require(script.Walk)
local Find = require(script.Find)
local Locate = require(script.Locate)
local Text = require(script.Text)
local ParentMap = require(script.ParentMap)
local Edits = require(script.Edits)
local ApplyEdits = require(script.ApplyEdits)
local HotComments = require(script.HotComments)
local UnusedVariables = require(script.Parent.Analysis.UnusedVariables)
local Shadowing = require(script.Parent.Analysis.Shadowing)
local Unreachable = require(script.Parent.Analysis.Unreachable)
local Globals = require(script.Parent.Analysis.Globals)
local Functions = require(script.Parent.Analysis.Functions)
local Calls = require(script.Parent.Analysis.Calls)
local Requires = require(script.Parent.Analysis.Requires)
local Complexity = require(script.Parent.Analysis.Complexity)
local Audit = require(script.Parent.Analysis.Audit)
local Rename = require(script.Parent.Analysis.Rename)
local TypeAnnotations = require(script.Parent.Analysis.TypeAnnotations)

--[=[
	One parsed Luau source file. It holds the source, root node, errors,
	comments, tokens and variables, and it has methods for walking, finding,
	editing and analysis. Create a Doc with `LewaParser.Parse` or
	`LewaParser.new(...):Parse(...)`.

	```lua
	local doc = LewaParser.Parse([[
		local count = 1
		print(count)
	]])

	print(doc.ok) -- true
	print(#doc:Find(LewaParser.Enums.Statements.Local)) -- 1
	```

	@class Doc
	@__index PublicMethods
]=]

--[=[
	The original source text. Edits do not change this field.
	@prop source string
	@within Doc
	@readonly
]=]

--[=[
	The root `Block` node. Use `Walk`, `Find`, or `root.statements` to inspect it.
	@prop root Types.Node
	@within Doc
	@readonly
]=]

--[=[
	Syntax errors found while parsing, in source order. Empty when `ok` is `true`.
	@prop errors { Types.ErrorRecord }
	@within Doc
	@readonly
]=]

--[=[
	Captured comments in source order. Empty when `captureComments` is `false`.
	@prop comments { Types.Comment }
	@within Doc
	@readonly
]=]

--[=[
	Hot comments such as `--!strict`, with their names.
	@prop hotcomments { Types.HotComment }
	@within Doc
	@readonly
]=]

--[=[
	`true` when `errors` is empty.
	@prop ok boolean
	@within Doc
	@readonly
]=]

--[=[
	Local variable records for the file, in declaration order.
	@prop variables { Types.Variable }
	@within Doc
	@readonly
]=]

--[=[
	The merged parse options used for this document.
	@prop options Types.Options
	@within Doc
	@readonly
]=]

--[=[
	Number of tokens in `tokens`.
	@prop tokenCount number
	@within Doc
	@readonly
]=]

--[=[
	Token records in source order.
	@prop tokens { Types.Token }
	@within Doc
	@readonly
]=]

local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

-- Types ----------------------------------------------------------------------

type Cache = {
	globals: { Types.GlobalInfo }?,
	functions: { Types.Node }?,
	typeAnnotations: { Types.TypeAnnotation }?,
	inferredTypeAnnotations: { Types.TypeAnnotation }?,
	calls: { Types.Node }?,
	requires: { Types.RequireInfo }?,
	unused: { Types.Issue }?,
	audit: { Types.Issue }?,
	shadowing: { Types.Issue }?,
	unreachable: { Types.Issue }?,
	complexity: Types.ComplexityStats?,
	rules: { Types.Issue }?,
}

type Public = {
	source: string,
	root: Types.Node,
	errors: { Types.ErrorRecord },
	comments: { Types.Comment },
	hotcomments: { Types.HotComment },
	ok: boolean,
	variables: { Types.Variable },
	options: Types.Options,
	tokenCount: number,
	tokens: { Types.Token },
}

type Private = {
	parentMap: { [Types.Node]: Types.Node }?,
	cache: Cache,
}

export type Doc = typeof(setmetatable({} :: Public, PublicAPI))

local Private = setmetatable({} :: { [Doc]: Private }, { __mode = "k" })

local Exposed = {}

-- Private methods -------------------------------------------------------------

-- (none yet)

-- Public methods --------------------------------------------------------------

-- Walking and searching ------------------------------------------------------

--[=[
	Visits every node in depth-first pre-order and calls `visitor(node, parent, depth)`.
	The root node has `parent = nil` and `depth = 0`.

	```lua
	local doc = LewaParser.Parse([[
		local x = 1
		print(x)
	]])

	doc:Walk(function(node, parent, depth)
		print(depth, doc:Text(node))
	end)
	```

	@param visitor Types.Visitor -- Function called as `(node, parent, depth)` for each node.
	@return Doc -- This document, so calls can be chained.
	@within Doc
]=]
function PublicMethods:Walk(visitor: Types.Visitor): Doc
	Walk.walk(self.root, visitor)
	return self
end

-- Accepts one kind symbol or an array of kind symbols.
--[=[
	Returns every node with the given kind, or any of the given kinds, in source order.

	```lua
	local doc = LewaParser.Parse([[
		local x = 1
		print(x)
	]])
	local E = LewaParser.Enums

	local locals = doc:Find(E.Statements.Local)
	print(#locals) -- 1
	print(doc:Text(locals[1])) -- local x = 1

	local mixed = doc:Find({ E.Statements.Local, E.Expressions.Call })
	print(#mixed) -- 2
	```

	@param kindOrKinds Types.Symbol | { Types.Symbol } -- One kind, or an array of kinds.
	@return { Types.Node } -- Matching nodes in source order.
	@within Doc
]=]
function PublicMethods:Find(kindOrKinds: Types.Symbol | { Types.Symbol }): { Types.Node }
	return Find.collect(self.root, kindOrKinds)
end

--[=[
	Returns `true` when `node` is not `nil` and its `kind` equals `kind`.

	```lua
	local doc = LewaParser.Parse("local x = 1")
	local E = LewaParser.Enums
	local node = doc:Find(E.Statements.Local)[1]

	print(doc:Is(node, E.Statements.Local)) -- true
	print(doc:Is(node, E.Expressions.Number)) -- false
	print(doc:Is(nil, E.Statements.Local)) -- false
	```

	@param node Types.Node? -- Node to check. `nil` returns `false`.
	@param kind Types.Symbol -- Expected node kind.
	@return boolean -- `true` when the node exists and has this kind.
	@within Doc
]=]
function PublicMethods:Is(node: Types.Node?, kind: Types.Symbol): boolean
	return node ~= nil and node.kind == kind
end

--[=[
	Returns the parent node, or `nil` for the root node.

	```lua
	local doc = LewaParser.Parse("local x = 1")
	local statement = doc:Find(LewaParser.Enums.Statements.Local)[1]

	print(doc:Parent(statement) == doc.root) -- true
	print(doc:Parent(doc.root)) -- nil
	```

	@param node Types.Node -- Node whose parent you want.
	@return Types.Node? -- Parent node, or `nil` for the root node.
	@within Doc
]=]
function PublicMethods:Parent(node: Types.Node): Types.Node?
	local private = Private[self]
	if not private.parentMap then
		private.parentMap = ParentMap.build(self.root)
	end
	return private.parentMap[node]
end

--[=[
	Returns the deepest node at a 0-based line and column. The node begin is
	inclusive and the end is exclusive.

	```lua
	local doc = LewaParser.Parse("local x = 1")
	local localNode = doc:Find(LewaParser.Enums.Statements.Local)[1]

	print(doc:At(0, 2) == localNode) -- true
	```

	@param line number -- 0-based line number.
	@param column number -- 0-based column number.
	@return Types.Node? -- Deepest node at that position, or `nil`.
	@within Doc
]=]
function PublicMethods:At(line: number, column: number): Types.Node?
	return Locate.at(self.root, line, column)
end

--[=[
	Returns the source text of a node, or the full source when `node` is `nil`.

	```lua
	local doc = LewaParser.Parse([[
		local x = 1
	]])

	print(doc:Text(doc.root.statements[1])) -- local x = 1
	print(doc:Text() == doc.source) -- true
	```

	@param node Types.Node? -- Node to read, or `nil` for the full source.
	@return string -- Source text covered by the node.
	@within Doc
]=]
function PublicMethods:Text(node: Types.Node?): string
	return Text.get(self.source, node)
end

-- Edits ----------------------------------------------------------------------

--[=[
	Returns an edit record that replaces the node text. The edit does not change
	the document until you pass it to [Apply].

	```lua
	local doc = LewaParser.Parse("local count = 1")
	local localNode = doc:Find(LewaParser.Enums.Statements.Local)[1]
	local edit = doc:Replace(localNode, "local count = 10")

	print(doc:Apply({ edit })) -- local count = 10
	```

	@param node Types.Node -- Node to replace.
	@param text string -- Replacement text.
	@return Types.Edit -- Edit record that replaces the node range.
	@within Doc
]=]
function PublicMethods:Replace(node: Types.Node, text: string): Types.Edit
	return Edits.replace(node, text)
end

--[=[
	Returns an edit record that removes the node. The record is the same as
	`Replace(node, "")`.

	```lua
	local doc = LewaParser.Parse([[
		local a = 1
		local b = 2
		return a
	]])
	local second = doc:Find(LewaParser.Enums.Statements.Local)[2]

	local newSource = doc:Apply({ doc:Remove(second) })
	print(#doc:Reparse(newSource):Find(LewaParser.Enums.Statements.Local)) -- 1
	```

	@param node Types.Node -- Node to remove.
	@return Types.Edit -- Edit record that replaces the node range with an empty string.
	@within Doc
]=]
function PublicMethods:Remove(node: Types.Node): Types.Edit
	return Edits.remove(node)
end

--[=[
	Returns an edit record that inserts text directly before the node. The text
	is inserted byte for byte, so include a newline when you need one.

	```lua
	local doc = LewaParser.Parse("local a = 1")
	local first = doc:Find(LewaParser.Enums.Statements.Local)[1]
	local edit = doc:InsertBefore(first, [[
	-- top
	]])

	print(doc:Apply({ edit }))
	-- -- top
	-- local a = 1
	```

	@param node Types.Node -- Node to insert before.
	@param text string -- Text to insert.
	@return Types.Edit -- Edit record with an empty range before the node.
	@within Doc
]=]
function PublicMethods:InsertBefore(node: Types.Node, text: string): Types.Edit
	return Edits.insertBefore(node, text)
end

--[=[
	Returns an edit record that inserts text directly after the node. The text
	is inserted byte for byte, so include a newline when you need one.

	```lua
	local doc = LewaParser.Parse("local a = 1")
	local first = doc:Find(LewaParser.Enums.Statements.Local)[1]
	local edit = doc:InsertAfter(first, [[

	return a
	]])

	print(doc:Apply({ edit }))
	-- local a = 1
	-- return a
	```

	@param node Types.Node -- Node to insert after.
	@param text string -- Text to insert.
	@return Types.Edit -- Edit record with an empty range after the node.
	@within Doc
]=]
function PublicMethods:InsertAfter(node: Types.Node, text: string): Types.Edit
	return Edits.insertAfter(node, text)
end

--[=[
	Applies edits and returns the new source text. Edits are sorted by start
	index, then applied from left to right. Edits must not overlap.

	```lua
	local doc = LewaParser.Parse("local x = 1")
	local node = doc:Find(LewaParser.Enums.Statements.Local)[1]

	local newSource, err = doc:Apply({
		doc:Replace(node, "local x = 2"),
	})
	print(newSource) -- local x = 2
	print(err) -- nil
	```

	@param edits { Types.Edit } -- Edit records to apply. Ranges must be valid and must not overlap.
	@return string? -- The new source text, or `nil` when the edits are invalid.
	@return string? -- An error message when the edits are invalid, or `nil` on success.
	@within Doc
]=]
function PublicMethods:Apply(edits: { Types.Edit }): (string?, string?)
	return ApplyEdits.apply(self.source, edits)
end

--[=[
	Returns edits that rename a local variable and every reference to it. The
	edits cover the declaration and any typed declaration name ranges.

	```lua
	local doc = LewaParser.Parse([[
		local count = 1
		print(count)
	]])
	local variable = doc.variables[1]

	local source, err = doc:Apply(doc:RenameVariable(variable, "total"))
	print(source)
	--	local total = 1
	--	print(total)
	print(err) -- nil
	```

	@param variable Types.Variable -- Variable record from `doc.variables` or `doc:Variables()`.
	@param newName string -- New local name.
	@return { Types.Edit } -- Edits for the declaration and all references.
	@within Doc
]=]
function PublicMethods:RenameVariable(variable: Types.Variable, newName: string): { Types.Edit }
	return Rename.variable(variable, newName)
end

--[=[
	Returns edits that rename global reads, global writes, and function
	declarations with `oldName`.

	```lua
	local doc = LewaParser.Parse([[
		counter = 0
		print(counter)
	]])

	local source = doc:Apply(doc:RenameGlobal("counter", "total"))
	print(source)
	--	total = 0
	--	print(total)
	```

	@param oldName string -- Global name to rename.
	@param newName string -- New global name.
	@return { Types.Edit } -- Edits for every matching global reference.
	@within Doc
]=]
function PublicMethods:RenameGlobal(oldName: string, newName: string): { Types.Edit }
	return Rename.global(self, oldName, newName)
end

--[=[
	Unparses a node, or the root block when `node` is `nil`, using the document
	`indent` option. Comments and original whitespace are not kept.

	```lua
	local doc = LewaParser.Parse([[
		local   x = 1
		return x
	]])

	print(doc:Unparse())
	-- local x = 1
	-- return x
	```

	@param node Types.Node? -- Node to unparse, or `nil` for the whole document.
	@return string -- Luau source text.
	@within Doc
]=]
function PublicMethods:Unparse(node: Types.Node?): string
	return Unparser.unparse(node or self.root, self.options.indent)
end

--[=[
	Formats one edit as a short `- before` and `+ after` diff. Long text is
	cut to `maxLength` characters and ends with `...`.

	```lua
	local doc = LewaParser.Parse("local x = 1")
	local node = doc:Find(LewaParser.Enums.Statements.Local)[1]
	local edit = doc:Replace(node, "local x = 2")

	print(doc:FormatEdit(edit))
	-- - local x = 1
	-- + local x = 2
	```

	@param edit Types.Edit -- Edit record to format.
	@param maxLength number? -- Maximum length of each side. Defaults to 80.
	@return string -- Two-line diff text.
	@within Doc
]=]
function PublicMethods:FormatEdit(edit: Types.Edit, maxLength: number?): string
	return Edits.format(edit, self.source, maxLength)
end

--[=[
	Parses new source with the same options and returns a new Doc. The original
	Doc is not changed.

	```lua
	local doc = LewaParser.Parse("local x = 1", { indent = "  " })
	local nextDoc = doc:Reparse("local y = 2")

	print(nextDoc:Unparse()) -- local y = 2
	print(nextDoc.options.indent) -- "  "
	```

	@param source string -- New source text to parse.
	@return Doc -- A new document with the same options.
	@within Doc
]=]
function PublicMethods:Reparse(source: string): Doc
	return Exposed.new(source, self.options)
end

-- Analysis (cached, because a document never changes) -----------------------

--[=[
	Returns the local variable records for the file. This is the same table as
	`doc.variables`.

	```lua
	local doc = LewaParser.Parse("local count = 1")
	print(doc:Variables()[1].name) -- count
	```

	@return { Types.Variable } -- Local variable records in declaration order.
	@within Doc
]=]
function PublicMethods:Variables(): { Types.Variable }
	return self.variables
end

--[=[
	Returns type annotations in source order. Set `inferTypes` to `true` to add
	inferred records for unannotated locals, parameters, returns, and
	expressions. The default is `false`.

	```lua
	local doc = LewaParser.Parse("local count: number = 1")

	local explicit = doc:TypeAnnotations()
	print(#explicit) -- 1
	print(explicit[1].name, explicit[1].text) -- count number

	local inferred = doc:TypeAnnotations(true)
	print(#inferred >= #explicit) -- true
	```

	@param inferTypes boolean? -- Set to `true` to include inferred type records. Defaults to `false`.
	@return { Types.TypeAnnotation } -- Annotation records in source order.
	@within Doc
]=]
function PublicMethods:TypeAnnotations(inferTypes: boolean?): { Types.TypeAnnotation }
	local cache = Private[self].cache
	if inferTypes == true then
		local cached = cache.inferredTypeAnnotations
		if not cached then
			cached = TypeAnnotations.list(self, true)
			cache.inferredTypeAnnotations = cached
		end
		return cached
	end
	local cached = cache.typeAnnotations
	if not cached then
		cached = TypeAnnotations.list(self, false)
		cache.typeAnnotations = cached
	end
	return cached
end

--[=[
	Returns the globals used in the file, one record per name in first-use
	order. A compound assignment counts as one read and one write.

	```lua
	local doc = LewaParser.Parse([[
		counter = 0
		counter += 1
		print(counter)
	]])

	for _, global in ipairs(doc:Globals()) do
		print(global.name, global.reads, global.writes)
	end
	-- counter 2 2
	-- print 1 0
	```

	@return { Types.GlobalInfo } -- Global records with reads, writes, and references.
	@within Doc
]=]
function PublicMethods:Globals(): { Types.GlobalInfo }
	local cache = Private[self].cache
	local cached = cache.globals
	if not cached then
		cached = Globals.compute(self)
		cache.globals = cached
	end
	return cached
end

--[=[
	Returns every `Expressions.Function` node in source order, including the
	function node inside a function statement or local function statement.

	```lua
	local doc = LewaParser.Parse([[
		local function greet(name)
			return name
		end
		print(greet("Lewa"))
	]])

	print(#doc:Functions()) -- 1
	```

	@return { Types.Node } -- Function expression nodes in source order.
	@within Doc
]=]
function PublicMethods:Functions(): { Types.Node }
	local cache = Private[self].cache
	local cached = cache.functions
	if not cached then
		cached = Functions.list(self)
		cache.functions = cached
	end
	return cached
end

--[=[
	Returns every `Expressions.Call` node in source order. The list includes
	regular calls and method calls.

	```lua
	local doc = LewaParser.Parse([[
		print("a")
		print("b")
	]])

	local calls = doc:Calls()
	print(#calls) -- 2
	print(doc:Text(calls[1])) -- print("a")
	```

	@return { Types.Node } -- Call expression nodes in source order.
	@within Doc
]=]
function PublicMethods:Calls(): { Types.Node }
	local cache = Private[self].cache
	local cached = cache.calls
	if not cached then
		cached = Calls.list(self)
		cache.calls = cached
	end
	return cached
end

--[=[
	Returns the top-level `require` call records for the file. Static arguments
	become normalized paths; dynamic arguments have no path.

	```lua
	local doc = LewaParser.Parse([[
		local a = require(script.Parent.Util)
		local b = require("./tools")
	]])

	for _, req in ipairs(doc:Requires()) do
		print(req.raw, req.path)
	end
	-- script.Parent.Util script.Parent.Util
	-- "./tools" ./tools
	```

	@return { Types.RequireInfo } -- Require records in source order.
	@within Doc
]=]
function PublicMethods:Requires(): { Types.RequireInfo }
	local cache = Private[self].cache
	local cached = cache.requires
	if not cached then
		cached = Requires.list(self)
		cache.requires = cached
	end
	return cached
end

--[=[
	Returns issues for local variables, parameters, and local functions that are
	never read. Names that match `options.ignorePattern` are skipped.

	```lua
	local doc = LewaParser.Parse([[
		local used = 1
		local never = 2
		print(used)
	]])

	for _, issue in ipairs(doc:UnusedVariables()) do
		print(issue.name, issue.message)
	end
	-- never variable 'never' is never used
	```

	@return { Types.Issue } -- Unused binding issues in source order.
	@within Doc
]=]
function PublicMethods:UnusedVariables(): { Types.Issue }
	local cache = Private[self].cache
	local cached = cache.unused
	if not cached then
		cached = UnusedVariables.compute(self)
		cache.unused = cached
	end
	return cached
end

--[=[
	Returns the combined results of [UnusedVariables], [Shadowing], and
	[Unreachable], sorted by location. Lint rules are not included.

	```lua
	local doc = LewaParser.Parse([[
		local outer = 1
		do
			local outer = 2
			print(outer)
		end
		return outer
		print("after return")
	]])

	for _, issue in ipairs(doc:Audit()) do
		print(issue.message)
	end
	-- 'outer' shadows an outer variable with the same name
	-- unreachable code after return
	```

	@return { Types.Issue } -- Combined analysis issues sorted by location.
	@within Doc
]=]
function PublicMethods:Audit(): { Types.Issue }
	local cache = Private[self].cache
	local cached = cache.audit
	if not cached then
		cached = Audit.compute(self)
		cache.audit = cached
	end
	return cached
end

--[=[
	Returns issues for local declarations that hide another local with the same
	name. Implicit `self` bindings are not reported.

	```lua
	local doc = LewaParser.Parse([[
		local x = 1
		do
			local x = 2
			print(x)
		end
		print(x)
	]])

	for _, issue in ipairs(doc:Shadowing()) do
		print(issue.message, issue.location.begin.line + 1)
	end
	-- 'x' shadows an outer variable with the same name 3
	```

	@return { Types.Issue } -- Shadowed-name issues in source order.
	@within Doc
]=]
function PublicMethods:Shadowing(): { Types.Issue }
	local cache = Private[self].cache
	local cached = cache.shadowing
	if not cached then
		cached = Shadowing.compute(self)
		cache.shadowing = cached
	end
	return cached
end

--[=[
	Returns issues for the first statement after `return`, `break`, or `continue`
	in the same block. Each block reports at most one issue.

	```lua
	local doc = LewaParser.Parse([[
		local function run()
			return 1
			print("never")
		end
	]])

	for _, issue in ipairs(doc:Unreachable()) do
		print(issue.message, issue.location.begin.line + 1)
	end
	-- unreachable code after return 3
	```

	@return { Types.Issue } -- Unreachable-code issues in source order.
	@within Doc
]=]
function PublicMethods:Unreachable(): { Types.Issue }
	local cache = Private[self].cache
	local cached = cache.unreachable
	if not cached then
		cached = Unreachable.compute(self)
		cache.unreachable = cached
	end
	return cached
end

--[=[
	Returns size and complexity counts for the file, plus a score. The score is
	`1 + branches + loops`.

	```lua
	local doc = LewaParser.Parse([[
		local function f(a, b)
			if a > b then
				for i = 1, a do
					if i % 2 == 0 then return i end
				end
			end
			return b
		end
		local unused = 1
		print(f(3, 1))
	]])

	local stats = doc:Complexity()
	print(stats.lines, stats.bytes) -- 11 158
	print(stats.functions, stats.loops, stats.branches) -- 1 1 3
	print(stats.maxNesting, stats.score) -- 4 5
	```

	@return Types.ComplexityStats -- Counts for lines, bytes, statements, functions, loops, branches, nesting, and score.
	@within Doc
]=]
function PublicMethods:Complexity(): Types.ComplexityStats
	local cache = Private[self].cache
	local cached = cache.complexity
	if not cached then
		cached = Complexity.compute(self)
		cache.complexity = cached
	end
	return cached
end

-- Rule engine ----------------------------------------------------------------

--[=[
	Runs the active lint rules in one walk and returns issue records. The result
	is cached when `options` is `nil`.

	```lua
	local E = LewaParser.Enums
	local Rules = LewaParser.Rules

	local noPrint = Rules.define({
		id = "my.no-print",
		title = "Avoid print",
		severity = E.Severity.Warning,
		confidence = E.Confidence.Exact,
		appliesTo = E.Expressions.Call,
		check = function(ctx, node)
			local callee = node.callee
			if callee.kind == E.Expressions.Global and callee.name == "print" then
				return {
					kind = "my.NoPrint",
					message = "avoid print",
					node = callee,
				}
			end
			return nil
		end,
	})

	local doc = LewaParser.Parse([[
		print(1)
		print(2)
	]], { rules = { noPrint } })

	local issues = doc:RunRules()
	print(#issues) -- 2
	print(issues[1].ruleId) -- my.no-print
	```

	@param options Types.Options? -- Optional rule options for this call. When `nil`, the Doc cache is used.
	@return { Types.Issue } -- Issue records in source order.
	@within Doc
]=]
function PublicMethods:RunRules(options: Types.Options?): { Types.Issue }
	if options == nil then
		local cache = Private[self].cache
		local cached = cache.rules
		if not cached then
			cached = Rules.run(self)
			cache.rules = cached
		end
		return cached
	end
	return Rules.run(self, options)
end

--[=[
	Applies rule fixes and returns the new source, or `nil` and an error when
	the fixes overlap or have invalid ranges.

	```lua
	local E = LewaParser.Enums
	local Rules = LewaParser.Rules

	local noPrint = Rules.define({
		id = "my.no-print",
		appliesTo = E.Expressions.Call,
		check = function(ctx, node)
			if node.callee.kind == E.Expressions.Global and node.callee.name == "print" then
				return { kind = "my.NoPrint", message = "avoid print", node = node.callee }
			end
			return nil
		end,
		fix = function(ctx, issue)
			return ctx:Replace(issue.node, "log")
		end,
	})

	local doc = LewaParser.Parse("print(1)", { rules = { noPrint } })
	local fixed, err = doc:FixRules()
	print(fixed) -- log(1)
	print(err) -- nil
	```

	@param issues { Types.Issue }? -- Issue list to fix. When `nil`, calls [RunRules] with `options`.
	@param options Types.Options? -- Optional parse and rule options, such as `passes`.
	@return string? -- The fixed source text, or `nil` when a fix fails.
	@return string? -- An error message when a fix fails, or `nil` on success.
	@within Doc
]=]
function PublicMethods:FixRules(issues: { Types.Issue }?, options: Types.Options?): (string?, string?)
	local list = issues or self:RunRules(options)
	return Rules.fix(self, list, options)
end

--[=[
	Parses source and returns a [Doc]. Use `LewaParser.Parse` for one call, or
	`LewaParser.new(options?):Parse(source)` to reuse options.

	@param source string -- Luau source text to parse.
	@param options Types.Options? -- Optional parse options.
	@return Doc -- The parsed document.
	@within Doc
]=]
function Exposed.new(source: string, options: Types.Options?): Doc
	options = options or {}
	local raw = Parser.parse(source, options)
	local self = setmetatable({
		source = source,
		root = raw.root,
		errors = raw.errors,
		comments = raw.comments,
		hotcomments = HotComments.extract(raw.comments, raw.tokens),
		ok = #raw.errors == 0,
		variables = raw.variables,
		options = options,
		tokenCount = raw.tokenCount,
		tokens = raw.tokens,
	} :: Public, PublicAPI)
	Private[self] = {
		cache = {},
	}
	return self
end

return Exposed
