-- Reports the first statement after a return, break, or continue in a block.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Walk = require(script.Parent.Parent.Doc.Walk)

local Unreachable = {}

local function terminates(kind: Types.Symbol): boolean
	return kind == E.Statements.Return or kind == E.Statements.Break or kind == E.Statements.Continue
end

function Unreachable.compute(doc: Types.DocLike): { Types.Issue }
	local results: { Types.Issue } = {}
	Walk.walk(doc.root, function(node: Types.Node)
		if node.kind == E.Statements.Block then
			local statements = node.statements :: { Types.Node }
			local count = #statements
			for i = 1, count do
				local stmt = statements[i]
				if terminates(stmt.kind) and i < count then
					local nextStmt: Types.Node = statements[i + 1]
					results[#results + 1] = {
						kind = E.Issues.UnreachableCode,
						severity = E.Severity.Warning,
						node = nextStmt,
						location = nextStmt.location,
						message = "unreachable code after " .. (if stmt.kind == E.Statements.Return then "return" else if stmt.kind == E.Statements.Break then "break" else "continue"),
					}
					break
				end
			end
		end
	end)
	return results
end

return Unreachable
