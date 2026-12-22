-- Reports local declarations that hide another local of the same name.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)

local Shadowing = {}

function Shadowing.compute(doc: Types.DocLike): { Types.Issue }
	local results = {}
	local variables = doc.variables
	for i = 1, #variables do
		local variable = variables[i]
		if variable.shadows and not variable.implicit and variable.kind ~= E.VariableKinds.Self then
			results[#results + 1] = {
				kind = E.Issues.ShadowedName,
				severity = E.Severity.Info,
				name = variable.name,
				variable = variable,
				shadowed = variable.shadows,
				location = variable.location,
				message = `'{variable.name}' shadows an outer variable with the same name`,
			}
		end
	end
	return results
end

return Shadowing
