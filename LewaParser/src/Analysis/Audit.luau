-- Merges unused-variable, shadowing, and unreachable-code findings.
local Types = require(script.Parent.Parent.Types)
local UnusedVariables = require(script.Parent.UnusedVariables)
local Shadowing = require(script.Parent.Shadowing)
local Unreachable = require(script.Parent.Unreachable)

local Audit = {}

local function sortByLocation(results: { Types.Issue }): { Types.Issue }
	table.sort(results, function(a: Types.Issue, b: Types.Issue)
		local la = (a.location :: Types.Location).begin
		local lb = (b.location :: Types.Location).begin
		if la.line ~= lb.line then
			return la.line < lb.line
		end
		return la.column < lb.column
	end)
	return results
end

Audit.sortByLocation = sortByLocation

function Audit.compute(doc: Types.DocLike): { Types.Issue }
	local results = {}
	local unused = UnusedVariables.compute(doc)
	for i = 1, #unused do
		results[#results + 1] = unused[i]
	end
	local shadowed = Shadowing.compute(doc)
	for i = 1, #shadowed do
		results[#results + 1] = shadowed[i]
	end
	local unreachable = Unreachable.compute(doc)
	for i = 1, #unreachable do
		results[#results + 1] = unreachable[i]
	end
	return sortByLocation(results)
end

return Audit
