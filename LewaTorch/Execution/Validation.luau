--!strict
local Validation = {}
function Validation.ValidateInputs(op, inputs, ctx) 
    local def = require(script.Parent.Operation).Get(op.name)
    if def and def.validate then
        def.validate(inputs, ctx)
    end
end
return Validation
