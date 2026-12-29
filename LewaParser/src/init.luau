-- LewaParser: fast Luau parser, analyzer, and multi-file project graph.
--
--   local LewaParser = require(path.to.LewaParser)
--   local E = LewaParser.Enums
--   local doc = LewaParser.Parse("local x = 1 return x")
--   doc:Walk(function(node, parent, depth) ... end)
local Types = require(script.Types)
local Enums = require(script.Enums)
local Doc = require(script.Doc)
local Edits = require(script.Doc.Edits)
local Unparser = require(script.Unparser)
local Project = require(script.Project)
local Rules = require(script.Rules)

local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

-- Types ----------------------------------------------------------------------

type Public = {
	options: Types.Options,
}

type Private = {}

export type Parser = typeof(setmetatable({} :: Public, PublicAPI))
type ParserPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

local Private = setmetatable({} :: { [Parser]: ParserPrivate }, { __mode = "k" })

local Exposed = {}

-- Private methods -------------------------------------------------------------

-- (none yet)

local function mergeOptions(base: Types.Options?, extra: Types.Options?): Types.Options?
	if not base then
		return extra
	end
	if not extra then
		return base
	end
	local merged = table.clone(base)
	for key, value in pairs(extra :: { [string]: Types.NodeValue }) do
		merged[key] = value :: Types.NodeValue
	end
	return merged
end

-- Public methods --------------------------------------------------------------

function PublicMethods:Parse(source: string, options: Types.Options?): Doc.Doc
	return Doc.new(source, mergeOptions(self.options, options))
end

function PublicMethods:Unparse(node: Types.Node?, indentString: string?): string
	return Unparser.unparse(node, indentString or self.options.indent)
end

-- Constructor ----------------------------------------------------------------

-- Creates a reusable parser with default options.
function Exposed.new(options: Types.Options?): Parser
	local self = setmetatable({ options = options or {} } :: Public, PublicAPI)
	local private = setmetatable({} :: Private, PrivateAPI)
	Private[self] = private
	return self
end

-- Module table ---------------------------------------------------------------

--[=[
	The LewaParser module. Use `LewaParser.Parse` for one-shot parsing, or
	`LewaParser.new` to keep one options table for many calls.

	```lua
	local doc = LewaParser.Parse([[
		local x = 1
		return x
	]])

	print(doc.ok) -- true
	print(doc:Unparse())
	-- local x = 1
	-- return x
	```

	@class LewaParser
]=]
local LewaParser = {
	Version = "1.0.0",
	Enums = Enums,
	Edits = Edits,
	Project = Project,
	Rules = Rules,
}

--[=[
	Creates a reusable parser with default options. The parser object has an
	`options` field, a `:Parse(source, options?)` method, and an
	`:Unparse(node?, indentString?)` method. Per-call options override the
	parser defaults.

	```lua
	local parser = LewaParser.new({ indent = "  " })
	local doc = parser:Parse([[
		do
		local x = 1
		end
	]])

	print(parser:Unparse(doc.root))
	-- do
	--   local x = 1
	-- end

	print(parser:Parse("return 1").ok) -- true
	```

	@param options Types.Options? -- Default options for every parse and unparse call.
	@return Parser -- A parser object with `options`, `:Parse` and `:Unparse`.
	@within LewaParser
]=]
function LewaParser.new(options: Types.Options?): Parser
	return Exposed.new(options)
end

--[=[
	Parses one source string and returns a [Doc]. Bad syntax does not throw:
	the Doc has `ok = false` and fills `errors`.

	```lua
	local doc = LewaParser.Parse([[
		local count = 1
		print(count)
	]])

	print(doc.ok, #doc.errors) -- true 0
	local bad = LewaParser.Parse("local = 1")
	print(bad.ok, #bad.errors > 0) -- false true
	```

	@param source string -- Luau source text to parse.
	@param options Types.Options? -- Parse options such as `rules`, `packs`, `indent` and `builtin`.
	@return Doc -- The parsed document.
	@within LewaParser
]=]
function LewaParser.Parse(source: string, options: Types.Options?): Doc.Doc
	return Doc.new(source, options)
end

--[=[
	Turns a syntax tree or node back into Luau source text. With `node = nil`,
	it returns an empty string. Comments and original whitespace are not kept.
	See [Unparser].

	```lua
	local doc = LewaParser.Parse("local x = 1 + 2")
	print(LewaParser.Unparse(doc.root)) -- local x = 1 + 2
	print(LewaParser.Unparse(nil) == "") -- true
	```

	@param node Types.Node? -- Node or root block to unparse, or `nil` for an empty string.
	@param indentString string? -- Indent string for nested blocks. Default is four spaces.
	@return string -- Luau source text.
	@within LewaParser
]=]
function LewaParser.Unparse(node: Types.Node?, indentString: string?): string

--[=[
	The module version string (`"1.0.0"`).
	@prop Version string
	@within LewaParser
	@readonly
]=]

--[=[
	All symbol enums, such as `Statements`, `Expressions`, `Types`, `Severity`
	and `Confidence`. Compare enum values with `==`.
	@prop Enums Types.EnumsTable
	@within LewaParser
	@readonly
]=]

--[=[
	Edit constructors: `replace`, `remove`, `insertBefore`, `insertAfter`,
	`range` and `format`.
	@prop Edits Types.EditsModule
	@within LewaParser
	@readonly
]=]

--[=[
	The multi-file project layer. Create one with
	`LewaParser.Project.new(files, options?)`.
	@prop Project Types.ProjectModule
	@within LewaParser
	@readonly
]=]

--[=[
	The rule backend: define, pack, pattern, resolve, run, edits and fix.
	@prop Rules Types.RulesModule
	@within LewaParser
	@readonly
]=]
	return Unparser.unparse(node, indentString)
end

return table.freeze(LewaParser)
