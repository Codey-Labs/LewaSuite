-- Builds edit lists for renaming locals and globals.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Walk = require(script.Parent.Parent.Doc.Walk)
local Edits = require(script.Parent.Parent.Doc.Edits)

local Rename = {}

function Rename.variable(variable: Types.Variable, newName: string): { Types.Edit }
	local edits = {}
	local nameRange = variable.nameRange
	if nameRange and nameRange[2] >= nameRange[1] then
		edits[#edits + 1] = Edits.range(nameRange[1], nameRange[2], newName)
	end
	local references = variable.references
	for i = 1, #references do
		edits[#edits + 1] = Edits.replace(references[i], newName)
	end
	local extraRanges = variable.extraNameRanges
	if extraRanges ~= nil then
		for i = 1, #extraRanges do
			edits[#edits + 1] = Edits.range(extraRanges[i][1], extraRanges[i][2], newName)
		end
	end
	return edits
end

function Rename.global(doc: Types.DocLike, oldName: string, newName: string): { Types.Edit }
	local edits = {}
	Walk.walk(doc.root, function(node)
		if node.kind == E.Expressions.Global and node.name == oldName then
			edits[#edits + 1] = Edits.replace(node, newName)
		elseif node.kind == E.Statements.Function and node.name == oldName and node.firstSegmentRange then
			edits[#edits + 1] = Edits.range(node.firstSegmentRange[1], node.firstSegmentRange[2], newName)
		end
	end)
	return edits
end

return Rename
