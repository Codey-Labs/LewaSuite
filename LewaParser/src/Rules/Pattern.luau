-- Small matcher helpers for rules. A pattern can be:
--   - a node kind symbol
--   - a predicate function
--   - an array of patterns (matches when any one matches)
--   - { kind = kindOrArray, where = function(node) }
local Types = require(script.Parent.Parent.Types)

local Pattern = {}

function Pattern.compile(spec: Types.PatternSpec): Types.PatternPredicate
	if type(spec) == "function" then
		return spec :: Types.PatternPredicate
	end
	if type(spec) == "table" then
		local specTable = spec :: { [string]: Types.NodeValue }
		if specTable.kind == nil then
			local alternatives: { Types.PatternPredicate } = {}
			local specList = spec :: { Types.PatternSpec }
			for i = 1, #specList do
				alternatives[i] = Pattern.compile(specList[i])
			end
			return function(node: Types.Node?): boolean
				for i = 1, #alternatives do
					if alternatives[i](node) then
						return true
					end
				end
				return false
			end
		end
		local kindValue = specTable.kind
		local kinds: { [Types.Symbol]: boolean }? = nil
		if type(kindValue) == "table" then
			local list: { [Types.Symbol]: boolean } = {}
			local kindList = kindValue :: { Types.Symbol }
			for i = 1, #kindList do
				list[kindList[i]] = true
			end
			kinds = list
		elseif kindValue ~= nil then
			local single: Types.Symbol = kindValue :: Types.Symbol
			kinds = { [single] = true }
		end
		local where = specTable.where :: Types.PatternPredicate?
		return function(node: Types.Node?): boolean
			if node == nil then
				return false
			end
			if kinds and not kinds[node.kind] then
				return false
			end
			if where and not where(node) then
				return false
			end
			return true
		end
	end
	local single: Types.Symbol = spec :: Types.Symbol
	local kinds: { [Types.Symbol]: boolean } = { [single] = true }
	return function(node: Types.Node?): boolean
		if node == nil then
			return false
		end
		return kinds[node.kind] == true
	end
end

local function compileOne(matcher: Types.PatternSpec): Types.PatternPredicate
	if type(matcher) == "function" then
		return matcher :: Types.PatternPredicate
	end
	return Pattern.compile(matcher)
end

function Pattern.all(...: Types.PatternSpec): Types.PatternPredicate
	local matchers: { Types.PatternSpec } = { ... }
	return function(node: Types.Node?): boolean
		for i = 1, #matchers do
			if not compileOne(matchers[i])(node) then
				return false
			end
		end
		return true
	end
end

function Pattern.any(...: Types.PatternSpec): Types.PatternPredicate
	local matchers: { Types.PatternSpec } = { ... }
	return function(node: Types.Node?): boolean
		for i = 1, #matchers do
			if compileOne(matchers[i])(node) then
				return true
			end
		end
		return false
	end
end

function Pattern.field(name: string, matcher: Types.PatternSpec): Types.PatternPredicate
	local check = compileOne(matcher)
	return function(node: Types.Node?): boolean
		if node == nil then
			return false
		end
		return check((node :: { [string]: Types.NodeValue })[name] :: Types.Node?)
	end
end

function Pattern.negate(matcher: Types.PatternSpec): Types.PatternPredicate
	local check = compileOne(matcher)
	return function(node: Types.Node?): boolean
		return not check(node)
	end
end

return table.freeze(Pattern)
