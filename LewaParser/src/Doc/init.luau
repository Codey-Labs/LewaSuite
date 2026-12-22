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

function PublicMethods:Walk(visitor: Types.Visitor): Doc
	Walk.walk(self.root, visitor)
	return self
end

-- Accepts one kind symbol or an array of kind symbols.
function PublicMethods:Find(kindOrKinds: Types.Symbol | { Types.Symbol }): { Types.Node }
	return Find.collect(self.root, kindOrKinds)
end

function PublicMethods:Is(node: Types.Node?, kind: Types.Symbol): boolean
	return node ~= nil and node.kind == kind
end

function PublicMethods:Parent(node: Types.Node): Types.Node?
	local private = Private[self]
	if not private.parentMap then
		private.parentMap = ParentMap.build(self.root)
	end
	return private.parentMap[node]
end

-- Deepest node at a 0-based line and column.
function PublicMethods:At(line: number, column: number): Types.Node?
	return Locate.at(self.root, line, column)
end

-- Source text of a node, or the full source when node is nil.
function PublicMethods:Text(node: Types.Node?): string
	return Text.get(self.source, node)
end

-- Edits ----------------------------------------------------------------------

function PublicMethods:Replace(node: Types.Node, text: string): Types.Edit
	return Edits.replace(node, text)
end

function PublicMethods:Remove(node: Types.Node): Types.Edit
	return Edits.remove(node)
end

function PublicMethods:InsertBefore(node: Types.Node, text: string): Types.Edit
	return Edits.insertBefore(node, text)
end

function PublicMethods:InsertAfter(node: Types.Node, text: string): Types.Edit
	return Edits.insertAfter(node, text)
end

-- Returns the new source string, or nil plus an error message.
function PublicMethods:Apply(edits: { Types.Edit }): (string?, string?)
	return ApplyEdits.apply(self.source, edits)
end

function PublicMethods:RenameVariable(variable: Types.Variable, newName: string): { Types.Edit }
	return Rename.variable(variable, newName)
end

function PublicMethods:RenameGlobal(oldName: string, newName: string): { Types.Edit }
	return Rename.global(self, oldName, newName)
end

function PublicMethods:Unparse(node: Types.Node?): string
	return Unparser.unparse(node or self.root, self.options.indent)
end

-- Small before/after diff text for one edit on this document's source.
function PublicMethods:FormatEdit(edit: Types.Edit, maxLength: number?): string
	return Edits.format(edit, self.source, maxLength)
end

-- Parses new source with the same options and returns a new document.
function PublicMethods:Reparse(source: string): Doc
	return Exposed.new(source, self.options)
end

-- Analysis (cached, because a document never changes) -----------------------

function PublicMethods:Variables(): { Types.Variable }
	return self.variables
end

-- Type annotations in source order. With inferTypes = true, includes inferred
-- records for unannotated variables, returns, and expressions. Defaults to false.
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

function PublicMethods:Globals(): { Types.GlobalInfo }
	local cache = Private[self].cache
	local cached = cache.globals
	if not cached then
		cached = Globals.compute(self)
		cache.globals = cached
	end
	return cached
end

function PublicMethods:Functions(): { Types.Node }
	local cache = Private[self].cache
	local cached = cache.functions
	if not cached then
		cached = Functions.list(self)
		cache.functions = cached
	end
	return cached
end

function PublicMethods:Calls(): { Types.Node }
	local cache = Private[self].cache
	local cached = cache.calls
	if not cached then
		cached = Calls.list(self)
		cache.calls = cached
	end
	return cached
end

function PublicMethods:Requires(): { Types.RequireInfo }
	local cache = Private[self].cache
	local cached = cache.requires
	if not cached then
		cached = Requires.list(self)
		cache.requires = cached
	end
	return cached
end

function PublicMethods:UnusedVariables(): { Types.Issue }
	local cache = Private[self].cache
	local cached = cache.unused
	if not cached then
		cached = UnusedVariables.compute(self)
		cache.unused = cached
	end
	return cached
end

function PublicMethods:Audit(): { Types.Issue }
	local cache = Private[self].cache
	local cached = cache.audit
	if not cached then
		cached = Audit.compute(self)
		cache.audit = cached
	end
	return cached
end

-- Local declarations that hide another local with the same name.
function PublicMethods:Shadowing(): { Types.Issue }
	local cache = Private[self].cache
	local cached = cache.shadowing
	if not cached then
		cached = Shadowing.compute(self)
		cache.shadowing = cached
	end
	return cached
end

-- Statements that follow a return, break, or continue in the same block.
function PublicMethods:Unreachable(): { Types.Issue }
	local cache = Private[self].cache
	local cached = cache.unreachable
	if not cached then
		cached = Unreachable.compute(self)
		cache.unreachable = cached
	end
	return cached
end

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

-- Runs active lint rules (single walk) and returns issue records.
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

-- Applies rule fixes and returns the new source text, or nil plus an error.
function PublicMethods:FixRules(issues: { Types.Issue }?, options: Types.Options?): (string?, string?)
	local list = issues or self:RunRules(options)
	return Rules.fix(self, list, options)
end

-- Constructor ----------------------------------------------------------------

-- Parses source and builds a document. `options` can include:
--   ignorePattern: string pattern for names to skip in unused-variable checks
--   indent: string indentation used by Unparse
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
