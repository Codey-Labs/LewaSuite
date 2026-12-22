-- Groups global name usages into read and write counts.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Walk = require(script.Parent.Parent.Doc.Walk)

local Globals = {}

function Globals.compute(doc: Types.DocLike): { Types.GlobalInfo }
	local byName: { [string]: Types.GlobalInfo } = {}
	local order: { Types.GlobalInfo } = {}
	Walk.walk(doc.root, function(node: Types.Node)
		if node.kind == E.Expressions.Global then
			local name = node.name :: string
			local entry = byName[name]
			if not entry then
				entry = { name = name, reads = 0, writes = 0, references = {} }
				byName[name] = entry
				order[#order + 1] = entry
			end
			if node.isWrite then
				entry.writes += 1
			end
			if not node.isWrite or node.isRead then
				entry.reads += 1
			end
			entry.references[#entry.references + 1] = node
		end
	end)
	return order
end

return Globals
