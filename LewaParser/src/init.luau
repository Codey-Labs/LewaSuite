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

local LewaParser = {
	Version = "1.0.0",
	Enums = Enums,
	Edits = Edits,
	Project = Project,
	Rules = Rules,
}

function LewaParser.new(options: Types.Options?): Parser
	return Exposed.new(options)
end

-- One-shot parse: returns a Doc.
function LewaParser.Parse(source: string, options: Types.Options?): Doc.Doc
	return Doc.new(source, options)
end

-- Turns a syntax tree or node back into Luau source.
function LewaParser.Unparse(node: Types.Node?, indentString: string?): string
	return Unparser.unparse(node, indentString)
end

return table.freeze(LewaParser)
