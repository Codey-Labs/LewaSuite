-- Normalizes rules, syntax features, and packs, then resolves the active sets
-- for one parse or analysis run.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)

local Registry = {}

-- Accepts nil, one item, or an array of items.
local function toList<T>(value: T | { T }?): { T }
	if value == nil then
		return {}
	end
	if type(value) ~= "table" then
		return { value :: T }
	end
	local record = value :: { [string]: Types.NodeValue }
	if record.id ~= nil
		or record.check ~= nil
		or record.parseCondition ~= nil
		or record.parseStatement ~= nil
		or record.parsePrefix ~= nil
	then
		return { value :: T }
	end
	return value :: { T }
end

-- Rule option values: false / "off" / "none" disable a rule, true keeps it,
-- and severity strings change its severity.
local function severityFrom(value: Types.RuleOptionValue?): Types.Symbol?
	if value == "info" then
		return E.Severity.Info
	elseif value == "warning" or value == "warn" then
		return E.Severity.Warning
	elseif value == "error" then
		return E.Severity.Error
	end
	return nil
end

local function withSeverity(rule: Types.Rule, severity: Types.Symbol): Types.Rule
	local copy = table.clone(rule)
	copy.severity = severity
	return table.freeze(copy)
end

local function normalizeAppliesTo(appliesTo: (Types.Symbol | { Types.Symbol } | Types.PatternPredicate)?): ({ Types.Symbol }?, boolean, Types.PatternPredicate?)
	if appliesTo == nil or appliesTo == "*" then
		return nil, true, nil
	end
	local kindType = type(appliesTo)
	if kindType == "function" then
		return nil, false, appliesTo :: Types.PatternPredicate
	end
	if kindType == "table" then
		local kinds: { Types.Symbol } = {}
		for _, kind in ipairs(appliesTo :: { Types.Symbol }) do
			kinds[#kinds + 1] = kind
		end
		if #kinds == 0 then
			return nil, true, nil
		end
		return table.freeze(kinds), false, nil
	end
	-- Symbols are opaque userdata values; compare by identity.
	return table.freeze({ appliesTo :: Types.Symbol }), false, nil
end

-- A rule is:
--   { id, title, description, severity, confidence, appliesTo, check, fix }
-- check(ctx, node) returns nil, one issue table, or an array of issue tables.
-- fix(ctx, issue, node) returns an edit or an array of edits.
function Registry.normalizeRule(spec: Types.RuleSpec): Types.Rule
	if type(spec) ~= "table" then
		error("rule must be a table", 2)
	end
	if spec.__normalizedRule then
		return spec :: Types.Rule
	end
	if type(spec.id) ~= "string" or spec.id == "" then
		error("rule needs a non-empty string id", 2)
	end
	if type(spec.check) ~= "function" then
		error(`rule '{spec.id}' needs a check function`, 2)
	end
	local kinds, wildcard, predicate = normalizeAppliesTo(spec.appliesTo)
	local rule: Types.Rule = {
		__normalizedRule = true,
		id = spec.id,
		title = spec.title or spec.id,
		description = spec.description,
		severity = spec.severity or E.Severity.Warning,
		confidence = spec.confidence or E.Confidence.Exact,
		appliesTo = spec.appliesTo,
		kinds = kinds,
		wildcard = wildcard,
		predicate = predicate,
		check = spec.check,
		fix = spec.fix,
	}
	return table.freeze(rule)
end

-- A syntax feature can extend parsing through these hooks:
--   parseCondition(p, mode) -> { node, enterScope?, leaveScope? } or nil
--   parseStatement(p) -> statement node or nil
--   parsePrefix(p) -> expression node or nil
function Registry.normalizeFeature(spec: Types.SyntaxFeatureSpec): Types.SyntaxFeature
	if type(spec) ~= "table" then
		error("syntax feature must be a table", 2)
	end
	if spec.__normalizedFeature then
		return spec :: Types.SyntaxFeature
	end
	if type(spec.id) ~= "string" or spec.id == "" then
		error("syntax feature needs a non-empty string id", 2)
	end
	if type(spec.parseCondition) ~= "function"
		and type(spec.parseStatement) ~= "function"
		and type(spec.parsePrefix) ~= "function"
	then
		error(`syntax feature '{spec.id}' needs parseCondition, parseStatement, or parsePrefix`, 2)
	end
	local feature: Types.SyntaxFeature = {
		__normalizedFeature = true,
		id = spec.id,
		title = spec.title or spec.id,
		description = spec.description,
		parseCondition = spec.parseCondition,
		parseStatement = spec.parseStatement,
		parsePrefix = spec.parsePrefix,
	}
	return table.freeze(feature)
end

function Registry.normalizePack(spec: Types.PackSpec): Types.Pack
	if type(spec) ~= "table" then
		error("rule pack must be a table", 2)
	end
	if spec.__normalizedPack then
		return spec :: Types.Pack
	end
	if type(spec.id) ~= "string" or spec.id == "" then
		error("rule pack needs a non-empty string id", 2)
	end
	local rules: { Types.Rule } = {}
	for _, raw in ipairs(toList(spec.rules)) do
		rules[#rules + 1] = Registry.normalizeRule(raw)
	end
	local syntax: { Types.SyntaxFeature } = {}
	for _, raw in ipairs(toList(spec.syntax)) do
		syntax[#syntax + 1] = Registry.normalizeFeature(raw)
	end
	local pack: Types.Pack = {
		__normalizedPack = true,
		id = spec.id,
		title = spec.title or spec.id,
		description = spec.description,
		rules = table.freeze(rules),
		syntax = table.freeze(syntax),
	}
	return table.freeze(pack)
end

-- Adds built-in packs (unless options.builtin == false), option packs, then
-- option rules and syntax features. Later entries with the same id replace
-- earlier ones, so user options can override a built-in rule or feature.
-- options.rules can also hold rule options by id:
--   { [ruleId] = false | "off" | true | "info" | "warn" | "error" }
function Registry.resolve(options: Types.Options, builtinPacks: { Types.Pack }): Types.Resolution
	local packs: { Types.Pack } = {}
	local ruleById: { [string]: number } = {}
	local rules: { Types.Rule } = {}
	local featureById: { [string]: number } = {}
	local syntax: { Types.SyntaxFeature } = {}

	local function addRule(rule: Types.Rule): ()
		local index = ruleById[rule.id]
		if index then
			rules[index] = rule
		else
			ruleById[rule.id] = #rules + 1
			rules[#rules + 1] = rule
		end
	end

	local function addFeature(feature: Types.SyntaxFeature): ()
		local index = featureById[feature.id]
		if index then
			syntax[index] = feature
		else
			featureById[feature.id] = #syntax + 1
			syntax[#syntax + 1] = feature
		end
	end

	if options.builtin ~= false then
		for _, pack in ipairs(builtinPacks) do
			packs[#packs + 1] = pack
		end
	end
	for _, raw in ipairs(toList(options.packs)) do
		packs[#packs + 1] = Registry.normalizePack(raw)
	end
	for _, pack in ipairs(packs) do
		for _, rule in ipairs(pack.rules) do
			addRule(rule)
		end
		for _, feature in ipairs(pack.syntax) do
			addFeature(feature)
		end
	end
	local config: { [string]: boolean | Types.Symbol } = {}
	local rawRules = options.rules
	if rawRules ~= nil then
		local list: { Types.RuleSpec } | { [string]: Types.RuleOptionValue }
		if type(rawRules) ~= "table" then
			list = { rawRules :: Types.RuleSpec }
		else
			local record = rawRules :: { [string]: Types.NodeValue }
			if record.id ~= nil or record.check ~= nil then
				list = { rawRules :: Types.RuleSpec }
			else
				list = rawRules :: { [string]: Types.RuleOptionValue }
			end
		end
		for _, raw in ipairs(list :: { Types.RuleSpec }) do
			addRule(Registry.normalizeRule(raw))
		end
		for key, value in pairs(list :: { [string]: Types.RuleOptionValue }) do
			if type(key) ~= "number" then
				if value == false or value == "off" or value == "none" then
					config[key] = false
				elseif value == true then
					config[key] = true
				else
					local severity = severityFrom(value)
					if severity == nil then
						error(`rule option '{tostring(key)}' must be false, true, "off", "info", "warn", or "error"`, 2)
					end
					config[key] = severity :: Types.Symbol
				end
			end
		end
	end
	for _, raw in ipairs(toList(options.syntax)) do
		addFeature(Registry.normalizeFeature(raw))
	end

	local active: { Types.Rule } = {}
	for _, rule in ipairs(rules) do
		local option = config[rule.id]
		if option == false then
			-- disabled by rule option
		elseif option ~= nil and option ~= true then
			active[#active + 1] = withSeverity(rule, option :: Types.Symbol)
		else
			active[#active + 1] = rule
		end
	end

	return {
		packs = table.freeze(packs),
		rules = table.freeze(active),
		syntax = table.freeze(syntax),
	}
end

return table.freeze(Registry)
