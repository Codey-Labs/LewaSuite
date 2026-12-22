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

local Rules = {}

Rules.Context = Context :: Types.ContextModule
Rules.Pattern = Pattern
Rules.packs = Packs
Rules.builtin = Packs.builtin

local defaultResolution = Registry.resolve({}, Packs.builtin)

-- Normalizes a custom rule record. See Registry.normalizeRule for fields.
function Rules.define(spec: Types.RuleSpec): Types.Rule
	return Registry.normalizeRule(spec)
end

-- Normalizes a pack of rules and syntax features.
function Rules.pack(spec: Types.PackSpec): Types.Pack
	return Registry.normalizePack(spec)
end

-- Builds a reusable rule predicate from a kind, pattern table, array, or function.
function Rules.pattern(spec: Types.PatternSpec): Types.PatternPredicate
	return Pattern.compile(spec)
end

-- Resolves built-in and option packs/rules/syntax into active sets.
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

-- Returns the active syntax features for parser options.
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

-- Runs all active rules on a document in one tree walk.
function Rules.run(doc: Types.DocLike, options: Types.Options?): { Types.Issue }
	local resolved = Rules.resolve(options or doc.options)
	return Engine.run(doc, resolved, options or doc.options)
end

-- Returns the edits that fix the given issues (or all active rules' issues).
function Rules.edits(doc: Types.DocLike, issues: { Types.Issue }?, options: Types.Options?): { Types.Edit }
	local resolved = Rules.resolve(options or doc.options)
	local list = issues or Engine.run(doc, resolved, options or doc.options)
	return Engine.edits(doc, list, resolved, options or doc.options)
end

-- Applies rule fixes and returns the new source text, or nil plus an error.
function Rules.fix(doc: Types.DocLike, issues: { Types.Issue }?, options: Types.Options?): (string?, string?)
	local resolved = Rules.resolve(options or doc.options)
	local list = issues or Engine.run(doc, resolved, options or doc.options)
	return Engine.fix(doc, list, resolved, options or doc.options)
end

return table.freeze(Rules)
